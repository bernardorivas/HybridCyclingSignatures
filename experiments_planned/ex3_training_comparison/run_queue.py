"""Queue driver of the Example 3 training comparison: data generation and all trainings, resumable.

Without ``--execute`` it prints the full plan (stages, dependencies, commands, outputs) and exits.

Stages, in priority order (a free slot takes the first stage whose dependencies are done):
1. ``data:<slope>:train`` and ``data:<slope>:heldout`` for the five slopes (``ex3_data.py``, CPU).
2. ``train:joint:s<seed>``: one joint model per seed, ``n_slopes * S`` steps (needs every training set).
3. ``train:independent:phi007:s<seed>``: the independent model at 0.07 rad, which is also stage 0 of the predictor-corrector chain of that seed (the computation would be identical, so it is not repeated).
4. ``train:pc:<slope>:s<seed>`` for 4.75, 5.00, 5.02, 5.20 degrees, each warm-started from, and anchored to, the previous stage of the same seed, in slope order.
5. ``train:independent:<slope>:s<seed>`` for the other four slopes.

Markers: ``<stages-dir>/<stage>.running`` (pid, command, start), ``.done`` (exit status, wall time, device), ``.failed``. Per-stage logs: ``<log-dir>/<stage>.log``. On restart, done stages are skipped; a stage whose ``.running`` marker names a live process is adopted and waited for; a stage interrupted without a live process has its partial output folder renamed to ``<folder>.incomplete-<time>`` (nothing is deleted) and is run again. Failed stages are not rerun unless ``--retry-failed``. The trainer and the data generator refuse to write into existing non-empty outputs. A live process is recognized by its arguments (``stage_process_alive``), ended ``.running`` markers are moved to ``<stages-dir>/history/``, and the memory rule also reserves the growth still expected from running stages (review fixes of 2026-11-18).

Resource rules checked before every launch:
- memory: ``MemAvailable - (estimate for the stage) - (sum over running stages of max(0, estimate - current RSS)) >= --mem-reserve-gb`` (3 GB);
- GPU (only for stages placed on the GPU): ``free GPU memory - (estimate) >= --gpu-free-min-mib`` (2048 MiB), from ``nvidia-smi``, and at most ``--max-gpu-procs`` of our processes on the GPU;
- CPU load: one-minute load average plus one at most ``--max-load``;
- at most ``--max-procs`` concurrent processes of this driver, and ``--launch-spacing`` seconds between launches (the load average lags).
``--device-policy cpu`` (default) runs everything on the CPU, one thread per process; ``auto`` places a training stage on the GPU when the GPU rule passes and otherwise on the CPU; ``gpu`` waits for the GPU rule. The benchmark of 2026-11-18 found one CPU thread faster than the shared GPU (``benchmark_2026-11-18b``), hence the default.

Usage (from ``code/``):
    python experiments_planned/ex3_training_comparison/run_queue.py              # print the plan
    python experiments_planned/ex3_training_comparison/run_queue.py --execute    # run it
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from psi_system import SLOPE_ORDER  # noqa: E402

OUT_DEFAULT = CODE_ROOT / "experiments_planned" / "outputs" / "ex3_training_comparison_2026-11-18"
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
PYTHON = str(CODE_ROOT / ".venv" / "bin" / "python")


@dataclass
class Stage:
    name: str
    kind: str                 # data or train
    cmd: list
    output: Path              # folder (train) or npz file (data)
    deps: tuple = ()
    gpu_capable: bool = False
    mem_gb: float = 1.7
    steps: int = 0
    info: dict = field(default_factory=dict)


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def build_plan(a) -> list[Stage]:
    py = [PYTHON]
    data = a.data_dir
    stages: list[Stage] = []
    slopes = a.slopes
    for s in slopes:
        for split in ("train", "heldout"):
            cmd = py + [str(HERE / "ex3_data.py"), "--out-dir", str(data), "--slope", s, "--split", split]
            n = a.data_n_trajectories if split == "train" else a.heldout_n_trajectories
            if n is not None:
                cmd += ["--n-trajectories", str(n)]
            if a.data_n_steps is not None:
                cmd += ["--n-steps", str(a.data_n_steps)]
            stages.append(Stage(f"data:{s}:{split}", "data", cmd, data / f"{s}_{split}.npz", (), False, a.mem_data_gb,
                                info={"slope": s, "split": split}))

    def train_cmd(arm, run_dir, extra):
        cmd = py + [str(HERE / "ex3_train.py"), "--arm", arm, "--data-dir", str(data), "--run-dir", str(run_dir),
                    "--budget-S", str(a.budget_S), "--curriculum-horizons", a.curriculum_horizons,
                    "--w-v", str(a.w_v), "--ode-method", a.ode_method]
        if a.ode_step_size is not None:
            cmd += ["--ode-step-size", str(a.ode_step_size)]
        if not a.adjoint:
            cmd += ["--no-adjoint"]
        if a.batch_size is not None:
            cmd += ["--batch-size", str(a.batch_size)]
        if a.log_every is not None:
            cmd += ["--log-every", str(a.log_every)]
        return cmd + extra

    runs = a.runs_dir
    train_deps = tuple(f"data:{s}:train" for s in slopes)
    first = slopes[0]
    for sd in a.seeds:
        rd = runs / "joint" / f"seed_{sd:03d}"
        stages.append(Stage(f"train:joint:s{sd}", "train",
                            train_cmd("joint", rd, ["--slopes", ",".join(slopes), "--seed", str(sd)]),
                            rd, train_deps, True, a.mem_train_gb, a.budget_S * len(slopes)))
    for sd in a.seeds:
        rd = runs / "independent" / first / f"seed_{sd:03d}"
        stages.append(Stage(f"train:independent:{first}:s{sd}", "train",
                            train_cmd("independent", rd, ["--slope", first, "--seed", str(sd)]),
                            rd, (f"data:{first}:train",), True, a.mem_train_gb, a.budget_S,
                            {"also": "stage 0 of the predictor-corrector chain"}))
    for sd in a.seeds:
        prev_name = f"train:independent:{first}:s{sd}"
        prev_dir = runs / "independent" / first / f"seed_{sd:03d}"
        for s in slopes[1:]:
            rd = runs / "pc" / s / f"seed_{sd:03d}"
            model = prev_dir / "model.pt"
            extra = ["--slope", s, "--seed", str(sd), "--init-from", str(model), "--anchor-from", str(model),
                     "--w-anchor", str(a.w_anchor)]
            name = f"train:pc:{s}:s{sd}"
            stages.append(Stage(name, "train", train_cmd("pc", rd, extra), rd, (prev_name, f"data:{s}:train"),
                                True, a.mem_train_gb, a.budget_S))
            prev_name, prev_dir = name, rd
    for s in slopes[1:]:
        for sd in a.seeds:
            rd = runs / "independent" / s / f"seed_{sd:03d}"
            stages.append(Stage(f"train:independent:{s}:s{sd}", "train",
                                train_cmd("independent", rd, ["--slope", s, "--seed", str(sd)]),
                                rd, (f"data:{s}:train",), True, a.mem_train_gb, a.budget_S))
    if a.only:
        pat = re.compile(a.only)
        keep = {st.name for st in stages if pat.search(st.name)}
        stages = [st for st in stages if st.name in keep]
    return stages


# ----------------------------------------------------------------------
# Resources
# ----------------------------------------------------------------------


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576.0
    return 0.0


def gpu_free_mib():
    try:
        out = subprocess.run([NVIDIA_SMI, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        used, total = [float(x) for x in out.stdout.strip().splitlines()[0].split(",")]
        return total - used
    except Exception:  # noqa: BLE001
        return None


def _proc_args(pid: int):
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a]


def stage_process_alive(pid: int, st: "Stage") -> bool:
    """True if ``pid`` is a live process of stage ``st``.

    Review fix (2026-11-18): the earlier test looked for the output path in the command line. A data stage's command line holds ``--out-dir``, ``--slope`` and ``--split``, never the ``.npz`` path, so a live data stage was taken for dead on restart and launched a second time. The process now matches if its arguments start with the stage command, or (for a plan rebuilt with other options) if they name the same output: the run directory of a training, or ``ex3_data.py`` with the same out-dir, slope and split.
    """
    args = _proc_args(pid)
    if not args:
        return False
    if args[:len(st.cmd)] == list(st.cmd):
        return True
    if st.kind == "train":
        return str(st.output) in args
    want = {"--out-dir": str(st.output.parent), "--slope": st.info.get("slope"), "--split": st.info.get("split")}
    if not any(a.endswith("ex3_data.py") for a in args):
        return False
    for flag, val in want.items():
        if flag not in args or args.index(flag) + 1 >= len(args) or args[args.index(flag) + 1] != val:
            return False
    return True


def rss_gb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        return None
    return None


def output_complete(st: Stage) -> bool:
    if st.kind == "data":
        return st.output.exists() and st.output.with_suffix(".json").exists()
    side = st.output / "ex3_run.json"
    if not (side.exists() and (st.output / "model.pt").exists()):
        return False
    try:
        return json.loads(side.read_text()).get("status") == "complete"
    except Exception:  # noqa: BLE001
        return False


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


class Driver:
    def __init__(self, a, stages):
        self.a = a
        self.stages = {st.name: st for st in stages}
        self.order = [st.name for st in stages]
        self.sdir = a.stages_dir
        self.ldir = a.log_dir
        self.running = {}   # name -> dict(proc or pid, device, start)
        self.last_launch = 0.0
        self.stop = False

    def marker(self, name, ext):
        return self.sdir / f"{safe(name)}.{ext}"

    def log(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.sdir / "queue.log", "a") as f:
            f.write(line + "\n")

    def status(self, name):
        if self.marker(name, "done").exists():
            return "done"
        if name in self.running:
            return "running"
        if self.marker(name, "failed").exists():
            return "failed"
        return "pending"

    def move_aside(self, st: Stage):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        targets = []
        if st.kind == "train" and st.output.exists():
            targets.append(st.output)
        if st.kind == "data":
            stem = st.output.with_suffix("").name
            targets += sorted(st.output.parent.glob(stem + ".tmp*")) if st.output.parent.exists() else []
            # An npz without its json record (interrupted between the two writes) is moved aside too.
            if st.output.exists() and not st.output.with_suffix(".json").exists():
                targets.append(st.output)
        for p in targets:
            dest = p.with_name(p.name + f".incomplete-{stamp}")
            p.rename(dest)
            self.log(f"moved partial output {p} -> {dest}")

    def recover(self):
        for name in self.order:
            st = self.stages[name]
            run_m = self.marker(name, "running")
            if self.marker(name, "done").exists():
                continue
            if run_m.exists():
                info = json.loads(run_m.read_text())
                if stage_process_alive(info["pid"], st):
                    self.running[name] = {"pid": info["pid"], "proc": None, "device": info["device"],
                                          "start": info["start"]}
                    self.log(f"adopted live stage {name} (pid {info['pid']})")
                    continue
                self.retire_marker(run_m)
                if output_complete(st):
                    self.finish(name, 0, info.get("device", "?"), info["start"], adopted=True)
                    continue
                self.log(f"stage {name} was interrupted")
                self.move_aside(st)
            elif self.marker(name, "failed").exists() and self.a.retry_failed:
                self.marker(name, "failed").rename(self.marker(name, f"failed.{int(time.time())}"))
                self.move_aside(st)
            elif not self.marker(name, "failed").exists() and output_complete(st):
                # Output exists without a marker (for example made by hand): never overwrite, mark done.
                self.finish(name, 0, "unknown", time.time(), adopted=True)
            elif st.kind == "train" and st.output.exists() and any(st.output.iterdir()):
                self.move_aside(st)

    def deps_done(self, st):
        # A dependency outside the plan (``--only``) counts as done only if its marker says so.
        return all(self.status(d) == "done" if d in self.stages else self.marker(d, "done").exists()
                   for d in st.deps)

    def choose_device(self, st):
        a = self.a
        n_gpu = sum(1 for r in self.running.values() if r["device"] == "cuda")
        # Review fix: MemAvailable does not yet show the growth of stages launched recently (a training grows
        # from about 0.5 GB at horizon 5 to about 1.5 GB at horizon 100), so that headroom is reserved too.
        growth = self.pending_growth_gb()
        mem_ok = mem_available_gb() - st.mem_gb - growth >= a.mem_reserve_gb
        load_ok = os.getloadavg()[0] + 1.0 <= a.max_load
        if not mem_ok:
            return None, f"memory (MemAvailable {mem_available_gb():.1f} GB, stage {st.mem_gb} GB, growth reserved {growth:.1f} GB)"
        want_gpu = st.gpu_capable and a.device_policy in ("auto", "gpu") and st.kind == "train"
        if want_gpu:
            free = gpu_free_mib()
            gpu_ok = free is not None and free - a.gpu_mem_mib >= a.gpu_free_min_mib and n_gpu < a.max_gpu_procs
            if gpu_ok:
                return "cuda", "ok"
            if a.device_policy == "gpu":
                return None, "gpu"
        if not load_ok:
            return None, "load"
        return "cpu", "ok"

    def pending_growth_gb(self) -> float:
        """Sum over running stages of (memory estimate - current resident memory), at least 0 each."""
        total = 0.0
        for name, r in self.running.items():
            rss = rss_gb(r["pid"])
            est = self.stages[name].mem_gb
            total += est if rss is None else max(0.0, est - rss)
        return total

    def launch(self, name, device):
        st = self.stages[name]
        cmd = list(st.cmd)
        if st.kind == "train":
            cmd += ["--device", device]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        logf = open(self.ldir / f"{safe(name)}.log", "a")
        logf.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {shlex.join(cmd)}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, cwd=str(CODE_ROOT), stdout=logf, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        start = time.time()
        self.running[name] = {"pid": proc.pid, "proc": proc, "device": device, "start": start, "logf": logf}
        self.marker(name, "running").write_text(json.dumps(
            {"pid": proc.pid, "device": device, "start": start, "cmd": cmd,
             "mem_available_gb": mem_available_gb(), "loadavg": os.getloadavg()}, indent=1))
        self.last_launch = start
        self.log(f"launched {name} on {device} (pid {proc.pid}); MemAvailable {mem_available_gb():.1f} GB")

    def finish(self, name, rc, device, start, adopted=False):
        st = self.stages[name]
        ok = rc == 0 and output_complete(st)
        info = {"exit_code": rc, "device": device, "start": start, "end": time.time(),
                "wall_seconds": time.time() - start, "adopted": adopted, "output": str(st.output)}
        if ok:
            self.marker(name, "done").write_text(json.dumps(info, indent=1))
            self.log(f"done {name} ({info['wall_seconds']:.0f} s, {device})")
        else:
            self.marker(name, "failed").write_text(json.dumps(info, indent=1))
            self.log(f"FAILED {name} (exit {rc}); log {self.ldir / (safe(name) + '.log')}")
        m = self.marker(name, "running")
        if m.exists():
            self.retire_marker(m)

    def retire_marker(self, m: Path):
        """Move a ``.running`` marker into ``<stages-dir>/history/`` (review fix: nothing is deleted)."""
        hist = self.sdir / "history"
        hist.mkdir(parents=True, exist_ok=True)
        m.rename(hist / f"{m.name}.{time.strftime('%Y%m%d-%H%M%S')}.{time.time_ns() % 1000000:06d}")

    def poll(self):
        for name in list(self.running):
            r = self.running[name]
            if r["proc"] is not None:
                rc = r["proc"].poll()
                if rc is None:
                    continue
                r["logf"].close()
            else:
                if stage_process_alive(r["pid"], self.stages[name]):
                    continue
                rc = 0 if output_complete(self.stages[name]) else -1
            del self.running[name]
            self.finish(name, rc, r["device"], r["start"])

    def run(self):
        self.sdir.mkdir(parents=True, exist_ok=True)
        self.ldir.mkdir(parents=True, exist_ok=True)
        (self.sdir / f"plan_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(
            [plan_row(self.stages[n]) for n in self.order], indent=1, default=str))
        self.recover()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        last_wait = ""
        while True:
            self.poll()
            pending = [n for n in self.order if self.status(n) == "pending"]
            if not pending and not self.running:
                break
            if self.stop:
                self.log("stop requested; running stages continue on their own and can be adopted on restart")
                return 1
            ready = [n for n in pending if self.deps_done(self.stages[n])]
            blocked_by_failure = [n for n in pending if any(self.status(d) == "failed" for d in self.stages[n].deps)]
            if not ready and not self.running:
                self.log(f"nothing can run; blocked by failed dependencies: {blocked_by_failure}")
                return 2
            if ready and len(self.running) < self.a.max_procs and time.time() - self.last_launch >= self.a.launch_spacing:
                for n in ready:
                    if n in blocked_by_failure:
                        continue
                    dev, why = self.choose_device(self.stages[n])
                    if dev is not None:
                        self.launch(n, dev)
                        break
                    msg = f"waiting ({why}) before {n}"
                    if msg != last_wait:
                        self.log(msg)
                        last_wait = msg
                    break
            time.sleep(self.a.poll)
        failed = [n for n in self.order if self.status(n) == "failed"]
        self.log(f"queue finished; failed stages: {failed}")
        return 1 if failed else 0


def plan_row(st: Stage):
    return {"stage": st.name, "kind": st.kind, "deps": list(st.deps), "output": str(st.output),
            "steps": st.steps, "mem_gb_estimate": st.mem_gb, "cmd": shlex.join(st.cmd), **st.info}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--out-root", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--stages-dir", type=Path, default=None)
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "runs" / "hcs" / "ex3")
    ap.add_argument("--seeds", type=str, default="1,2,3")
    ap.add_argument("--slopes", type=str, default=",".join(SLOPE_ORDER))
    ap.add_argument("--budget-S", type=int, default=3000, help="steps per slope model (benchmark rule: 3000)")
    ap.add_argument("--curriculum-horizons", type=str, default="5,10,25,50,100")
    ap.add_argument("--ode-method", type=str, default="rk4")
    ap.add_argument("--ode-step-size", type=float, default=0.01)
    ap.add_argument("--adjoint", action="store_true", help="use the adjoint (default off, benchmark choice)")
    ap.add_argument("--w-v", type=float, default=1.0)
    ap.add_argument("--w-anchor", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=None, help="testing only")
    ap.add_argument("--log-every", type=int, default=None, help="testing only")
    ap.add_argument("--data-n-trajectories", type=int, default=None, help="testing only")
    ap.add_argument("--heldout-n-trajectories", type=int, default=None, help="testing only")
    ap.add_argument("--data-n-steps", type=int, default=None, help="testing only")
    ap.add_argument("--max-procs", type=int, default=4)
    ap.add_argument("--device-policy", choices=("cpu", "auto", "gpu"), default="cpu")
    ap.add_argument("--max-gpu-procs", type=int, default=1)
    ap.add_argument("--mem-reserve-gb", type=float, default=3.0)
    ap.add_argument("--mem-train-gb", type=float, default=1.7)
    ap.add_argument("--mem-data-gb", type=float, default=0.6)
    ap.add_argument("--gpu-free-min-mib", type=float, default=2048.0)
    ap.add_argument("--gpu-mem-mib", type=float, default=700.0, help="GPU memory estimate per training process")
    ap.add_argument("--max-load", type=float, default=16.0)
    ap.add_argument("--launch-spacing", type=float, default=60.0)
    ap.add_argument("--poll", type=float, default=20.0)
    ap.add_argument("--only", type=str, default=None, help="regular expression on stage names (testing)")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args(argv)
    a.data_dir = a.data_dir or a.out_root / "data"
    a.runs_dir = a.runs_dir or a.out_root / "runs"
    a.stages_dir = a.stages_dir or a.out_root / "_stages"
    a.seeds = [int(s) for s in a.seeds.split(",") if s]
    a.slopes = [s for s in a.slopes.split(",") if s]
    if a.slopes[0] != SLOPE_ORDER[0]:
        raise SystemExit("the first slope must be phi007 (start of the predictor-corrector chain)")
    stages = build_plan(a)
    total_steps = {}
    for st in stages:
        if st.kind == "train":
            arm = st.name.split(":")[1]
            total_steps[arm] = total_steps.get(arm, 0) + st.steps
    if not a.execute:
        print(f"plan: {len(stages)} stages; S = {a.budget_S}; seeds {a.seeds}; slopes {a.slopes}")
        print(f"gradient steps per arm (all seeds; the pc arm also uses the independent 0.07 rad runs): {total_steps}")
        print(f"resources: max {a.max_procs} processes, device policy {a.device_policy}, memory reserve "
              f"{a.mem_reserve_gb} GB, GPU free minimum {a.gpu_free_min_mib} MiB; markers in {a.stages_dir}; "
              f"logs in {a.log_dir}")
        for st in stages:
            r = plan_row(st)
            print(f"\n- {r['stage']}  deps={r['deps']}  steps={r['steps']}\n  out: {r['output']}\n  cmd: {r['cmd']}")
        return 0
    return Driver(a, stages).run()


if __name__ == "__main__":
    raise SystemExit(main())
