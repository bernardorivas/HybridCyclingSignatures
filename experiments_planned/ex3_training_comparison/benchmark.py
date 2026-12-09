"""Benchmark of the Ex3 trainer on this machine, solver accuracy check, and the budget rule for S.

Measures seconds per gradient step of the Ex3 loss (chyll_v2 ``forward_step`` with ``w_v = 1``, batch 64, latent dimension 11) at the curriculum horizons, for each ODE solver configuration, at two weight states (``init``: seed 1 at initialization; ``trained``: the archived ``compass_gait_phi007`` weights fed with the same slices in absolute angles, as a stand-in for a trained field, whose adaptive solver cost is higher). Then checks the fixed-step solvers against a tight dopri5 rollout of the trained field, and projects the makespan of the full queue (``run_queue.py`` plan) with list scheduling for candidate values of S.

Budget rule (fixed before any training): S is the largest multiple of 250 such that the projected makespan with ``--slots`` concurrent processes is at most ``--target-hours``, using the per-step cost of the chosen solver at the ``trained`` state (or the larger of the two states), plus the measured data-generation time. The solver is the cheapest configuration whose rollout error over 100 steps against the tight reference is below ``--max-solver-error`` (relative to the latent scale), else dopri5 with the adjoint (the chyll_v2 default).

Usage (from ``code/``):
    OMP_NUM_THREADS=1 python experiments_planned/ex3_training_comparison/benchmark.py --out-dir <dir> [--gpu]
"""
from __future__ import annotations

import argparse
import copy
import heapq
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from torchdiffeq import odeint  # noqa: E402

from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402
from chyll_v2.chyll_v2.ode import make_ode_func  # noqa: E402
from chyll_v2.chyll_v2.train import forward_step, seed_training  # noqa: E402
from ex3_data import generate, load_dataset  # noqa: E402
from ex3_models import compass_config, make_labeled_loader  # noqa: E402
from psi_system import SLOPE_BY_LABEL  # noqa: E402

SOLVERS = {
    "dopri5_adjoint": {"ode_method": "dopri5", "ode_use_adjoint": True},
    "rk4_0p01": {"ode_method": "rk4", "ode_use_adjoint": False, "ode_step_size": 0.01},
    "rk4_0p025": {"ode_method": "rk4", "ode_use_adjoint": False, "ode_step_size": 0.025},
}
HORIZONS = (5, 10, 25, 50, 100)


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576.0
    return float("nan")


def time_steps(cfg, nets, ode_func, loader, horizon, device, n_steps, theta_shift):
    optim = torch.optim.AdamW(nets.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    it = iter(loader)
    times = torch.linspace(0.0, (horizon - 1) * cfg.tau, horizon, device=device)
    out = []
    for k in range(n_steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        states = batch[0].to(device) - theta_shift
        t0 = time.time()
        losses = forward_step(nets, cfg, states, batch[2].to(device), batch[3].to(device), ode_func, times)
        optim.zero_grad(set_to_none=True)
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(nets.parameters(), cfg.grad_clip)
        optim.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if k > 0:  # the first step is a warm-up
            out.append(time.time() - t0)
    return float(np.mean(out)), [float(x) for x in out]


def solver_accuracy(cfg_base, nets, trajs, phi, device, n_batch=16):
    """Max latent error over 100 steps of each fixed-step solver against dopri5 at rtol 1e-9."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(trajs), size=n_batch)
    x0 = np.stack([trajs[i].states[rng.integers(0, len(trajs[i]) - 100)] for i in idx])
    x0[:, :2] -= phi
    func = make_ode_func(nets.vfield).to(device)
    func64 = make_ode_func(copy.deepcopy(nets.vfield).double()).to(device)
    with torch.no_grad():
        z0 = nets.encoder(torch.as_tensor(x0, dtype=torch.float32, device=device))
        t = torch.linspace(0.0, 99 * cfg_base.tau, 100, device=device)
        # Reference: the same field in double precision, dopri5 at rtol 1e-9.
        ref = odeint(func64, z0.double(), t.double(), method="dopri5", rtol=1e-9, atol=1e-11)
        scale = float(ref.std(dim=(0, 1)).norm())
        out = {"latent_scale_std_norm": scale}
        for name, s in SOLVERS.items():
            if s["ode_method"] == "dopri5":
                z = odeint(func, z0, t, method="dopri5", rtol=cfg_base.ode_rtol, atol=cfg_base.ode_atol)
            else:
                z = odeint(func, z0, t, method="rk4", options={"step_size": s["ode_step_size"]})
            err = (z.double() - ref).norm(dim=-1)
            out[name] = {"max_latent_error": float(err.max()), "max_relative_to_scale": float(err.max() / scale),
                         "mean_latent_error": float(err.mean())}
    return out


def plan_jobs(S, seeds=(1, 2, 3), slopes=("phi007", "phi_1", "phi_2", "phi_3", "phi_4_cloud")):
    """Training jobs as (name, n_steps, deps) in the priority order of run_queue.py."""
    jobs = []
    for sd in seeds:
        jobs.append((f"joint_s{sd}", 5 * S, ()))
    for sd in seeds:
        jobs.append((f"ind_{slopes[0]}_s{sd}", S, ()))
    for sd in seeds:
        prev = f"ind_{slopes[0]}_s{sd}"
        for sl in slopes[1:]:
            name = f"pc_{sl}_s{sd}"
            jobs.append((name, S, (prev,)))
            prev = name
    for sl in slopes[1:]:
        for sd in seeds:
            jobs.append((f"ind_{sl}_s{sd}", S, ()))
    return jobs


def simulate_makespan(jobs, sec_per_step, slots, t_data):
    """Greedy list scheduling in priority order: a free slot takes the first ready job."""
    done_at = {}
    running = []  # heap of (finish, name)
    pending = list(jobs)
    now = t_data
    free = slots
    while pending or running:
        launched = True
        while free > 0 and launched:
            launched = False
            for i, (name, steps, deps) in enumerate(pending):
                if all(d in done_at and done_at[d] <= now for d in deps):
                    heapq.heappush(running, (now + steps * sec_per_step, name))
                    pending.pop(i)
                    free -= 1
                    launched = True
                    break
        if not running:
            raise RuntimeError("deadlock in the plan")
        finish, name = heapq.heappop(running)
        now = finish
        done_at[name] = finish
        free += 1
    return now


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gpu", action="store_true", help="also time the GPU at horizons 5 to 50")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--target-hours", type=float, default=13.0)
    ap.add_argument("--max-solver-error", type=float, default=1e-3)
    ap.add_argument("--steps-short", type=int, default=4, help="timed steps at horizons below 50")
    ap.add_argument("--steps-long", type=int, default=2, help="timed steps at horizons 50 and 100")
    ap.add_argument("--timings-from", type=Path, default=None,
                    help="reuse the timing rows (JSON lines) of an earlier benchmark log instead of timing again")
    ap.add_argument("--data-from", type=Path, default=None,
                    help="reuse the 16-trajectory data directory of an earlier benchmark run")
    args = ap.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} exists and is not empty")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "mem_available_gb_start": mem_available_gb(),
              "loadavg_start": os.getloadavg(), "torch_threads": torch.get_num_threads()}

    if args.data_from is not None:
        data_dir = args.data_from
        meta = json.loads((data_dir / "phi007_train.json").read_text())
        report["data_generation"] = {"n_trajectories": 16, "seconds": meta["generation_seconds"],
                                     "report": meta["generation_report"], "reused_from": str(data_dir)}
    else:
        data_dir = args.out_dir / "data"
        t0 = time.time()
        meta = generate("phi007", "train", data_dir, n_trajectories=16)
        report["data_generation"] = {"n_trajectories": 16, "seconds": time.time() - t0,
                                     "report": meta["generation_report"]}
    trajs, _ = load_dataset(data_dir, "phi007", "train")
    phi = SLOPE_BY_LABEL["phi007"].phi
    archived = CODE_ROOT / "chyll_v2" / "runs" / "compass_gait_phi007" / "model.pt"

    devices = [torch.device("cpu")]
    if args.gpu and torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    timings = []
    if args.timings_from is not None:
        for line in args.timings_from.read_text().splitlines():
            line = line.strip()
            if line.startswith("{") and '"device"' in line and '"horizon"' in line:
                timings.append(json.loads(line))
        report["timings_reused_from"] = str(args.timings_from)
        devices = []
    for device in devices:
        for state_name in ("init", "trained"):
            for sname, sopts in SOLVERS.items():
                cfg = compass_config()
                cfg.w_v = 1.0
                for k, v in sopts.items():
                    setattr(cfg, k, v)
                for horizon in HORIZONS:
                    if device.type == "cuda" and horizon > 50:
                        continue
                    seed_training(1)
                    nets = CHyLLv2Networks(cfg).to(device)
                    shift = torch.zeros(5, device=device)
                    if state_name == "trained":
                        nets.load_state_dict(torch.load(archived, map_location=device, weights_only=True))
                        shift[:2] = phi
                    func = make_ode_func(nets.vfield).to(device)
                    loader = make_labeled_loader(trajs, [0] * len(trajs), horizon, cfg.batch_size,
                                                 cfg.glue_s_high, cfg.glue_s_low, 1)
                    n = args.steps_long if horizon >= 50 else args.steps_short
                    try:
                        mean, all_t = time_steps(cfg, nets, func, loader, horizon, device, n, shift)
                        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                        row = {"device": device.type, "state": state_name, "solver": sname, "horizon": horizon,
                               "sec_per_step": mean, "samples": all_t, "peak_gpu_bytes": peak,
                               "loadavg": os.getloadavg()[0], "mem_available_gb": mem_available_gb()}
                    except Exception as exc:  # noqa: BLE001
                        row = {"device": device.type, "state": state_name, "solver": sname, "horizon": horizon,
                               "error": repr(exc)}
                    print(json.dumps(row), flush=True)
                    timings.append(row)
                    del nets
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
    report["timings"] = timings

    cfg = compass_config()
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(torch.load(archived, map_location="cpu", weights_only=True))
    report["solver_accuracy_trained_phi007"] = solver_accuracy(cfg, nets, trajs, phi, torch.device("cpu"))

    # Budget rule.
    def mean_cost(solver, device="cpu"):
        per_h = []
        for h in HORIZONS:
            vals = [r["sec_per_step"] for r in timings if r.get("device") == device and r.get("solver") == solver
                    and r.get("horizon") == h and "sec_per_step" in r]
            if not vals:
                return None
            per_h.append(max(vals))  # larger of the init and trained states
        return float(np.mean(per_h)), per_h

    acc = report["solver_accuracy_trained_phi007"]
    candidates = [s for s in SOLVERS if s != "dopri5_adjoint"
                  and acc[s]["max_relative_to_scale"] < args.max_solver_error]
    costs = {s: mean_cost(s) for s in SOLVERS}
    eligible = [s for s in candidates if costs[s] is not None]
    chosen = min(eligible, key=lambda s: costs[s][0]) if eligible else "dopri5_adjoint"
    if costs["dopri5_adjoint"] is not None and costs[chosen][0] > costs["dopri5_adjoint"][0]:
        chosen = "dopri5_adjoint"
    c_bar = costs[chosen][0]
    per_traj = report["data_generation"]["seconds"] / 16.0
    # 800 training + 100 held-out trajectories per slope, 20 percent for redraws, five slopes on the slots.
    t_data = per_traj * 900 * 1.2 * int(np.ceil(5 / args.slots))
    target = args.target_hours * 3600.0
    table = []
    best = None
    for S in range(250, 10001, 250):
        span = simulate_makespan(plan_jobs(S), c_bar, args.slots, t_data)
        table.append({"S": S, "makespan_hours": span / 3600.0})
        if span <= target:
            best = S
    report["budget_rule"] = {
        "solver_costs_mean_sec_per_step": {s: c for s, c in costs.items()},
        "solver_candidates_below_error": candidates,
        "chosen_solver": chosen,
        "chosen_solver_options": SOLVERS[chosen],
        "mean_sec_per_step_used": c_bar,
        "slots": args.slots,
        "target_hours": args.target_hours,
        "data_generation_seconds_per_slope_estimate": t_data,
        "makespan_table": table,
        "S": best,
        "total_gradient_steps_per_arm_and_seed": None if best is None else 5 * best,
    }
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["mem_available_gb_end"] = mem_available_gb()
    (args.out_dir / "benchmark.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["budget_rule"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
