"""Curve hypothesis audit of the multi-seed signature runs E5 and E5b (shared code of E5_watch.py).

Runs are discovered from the plan files the queue drivers write (matched-plan.json of
run_multiseed_matched.py, encoder-only-plan.json of run_multiseed_encoder_only.py): every record
with stage "signature" or "signature_fd" is one signature run. A run is complete when its stage
marker <root>/_stages/<key>.done exists, or when the driver's last output file
subsegments_<base>_metadata.txt exists and is older than two minutes.

The audit of one run (audit_run) writes only into
    curve_hypothesis_audit_2026-11-18/E5/<lane>/<experiment>/seed_XXX/
and never into a training output folder:
    ground_truth/     tags (cascade lifts only: rebuilt here, see cascade_tags)
    descriptor.json   run descriptor of run_audit.py (T4)
    audit/            T4 output: tags, edge classes, T1, T3 (tool) or T3_window (windowed copy)
    independent_check.json
    status.json       everything the summary needs, read from the output files above

Lanes: matched_gpu and matched_cpu (E5), encoder_only_spec and encoder_only_e5_weights (E5b).
Experiments: rimless, phi007, phi_3 (cascade lift with encoder JVP tangents), phi_3_fd (E5b only:
the same positions with tag-aware finite-difference tangents).

T3 variant. The tool signature_modes.jl maps every pair of the lift with d_C <= edge_max. That is
fine for the rimless (960 samples) and phi = 0.07 (1260 samples) lifts, but a cascade lift has
about 24000 samples and 17 million such pairs at 0.45, beyond the memory budget. For those, the
windowed copy E5_signature_modes_window.jl maps only the pairs with j - i < W, W the largest
stored segment length, which leaves every rank of every stored segment unchanged.

Ext grid. When the stored radius grid has no radius above the largest consecutive distance (the
bound), T3 is asked for an extra grid [0, E] with step boxsize / 60 that ends at least one step
above the bound, so that the ranks of every mode are known at the first radius above the bound.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "JULIA_NUM_THREADS"):
    os.environ[_k] = "1"

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
TOOLS = CODE / "experiments_planned" / "curve_hypothesis_audit"
FAMILIES = TOOLS / "families"
OUTPUTS = CODE / "experiments_planned" / "outputs"
AUDIT_ROOT = OUTPUTS / "curve_hypothesis_audit_2026-11-18" / "E5"
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = CODE / "period_doubling" / "julia"
WINDOW_T3 = FAMILIES / "E5_signature_modes_window.jl"
INDEPENDENT = TOOLS / "independent_checks.jl"
CASCADE_SOURCE_DIR = CODE / "period_doubling" / "data" / "compass_gait"

ROOTS = [
    {"name": "matched_gpu", "family": "E5", "root": OUTPUTS / "multiseed_matched_2026-11-17",
     "plan": "matched-plan.json", "outcomes": "matched-outcomes.json", "session": "e5-multiseed"},
    {"name": "matched_cpu", "family": "E5", "root": OUTPUTS / "multiseed_matched_cpu_2026-11-17",
     "plan": "matched-plan.json", "outcomes": "matched-outcomes.json", "session": "e5-multiseed-cpu"},
    {"name": "encoder_only", "family": "E5b", "root": OUTPUTS / "multiseed_encoder_only_2026-11-17",
     "plan": "encoder-only-plan.json", "outcomes": "encoder-only-outcomes.json", "session": "e5b-encoder-only"},
]
TRAINING_ROOTS = [r["root"] for r in ROOTS]
EXPERIMENT_ORDER = {"rimless": 0, "phi007": 1, "phi_3": 2, "phi_3_fd": 3}
MAX_ATTEMPTS = 2
MEM_MIN_GB = 3.0
EDGE_BYTES_BUDGET = 0.8e9


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for ln in fh:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1048576
    return 0.0


def guard_output(path: Path, audit_root: Path) -> None:
    """Refuse any output path outside the audit root or inside a training output folder."""
    p = path.resolve()
    a = audit_root.resolve()
    if p != a and a not in p.parents:
        raise RuntimeError(f"refusing to write outside {a}: {p}")
    for t in TRAINING_ROOTS:
        t = t.resolve()
        if p == t or t in p.parents:
            raise RuntimeError(f"refusing to write inside a training output folder: {p}")


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------

def opt(argv: list[str], key: str, default=None):
    """Value of the last occurrence of an option (as the Julia driver reads it)."""
    val = default
    for i, item in enumerate(argv[:-1]):
        if item == key:
            val = argv[i + 1]
    return val


def parse_lengths(spec: str) -> list[int]:
    if ":" in spec:
        a, s, b = (int(x) for x in spec.split(":"))
        return list(range(a, b + 1, s))
    return [int(x) for x in spec.split(",")]


def discover(roots=None, audit_root: Path = AUDIT_ROOT) -> list[dict]:
    """Every signature run listed in the plan files that exist, with its state."""
    runs = []
    for R in roots or ROOTS:
        plan_path = Path(R["root"]) / R["plan"]
        if not plan_path.exists():
            continue
        plan = json.loads(plan_path.read_text())["plan"]
        for rec in plan:
            if rec["stage"] not in ("signature", "signature_fd"):
                continue
            arm = rec.get("arm")
            lane = R["name"] if arm is None else f"{R['name']}_{arm}"
            exp = rec["experiment"] + ("_fd" if rec["stage"] == "signature_fd" else "")
            seed = int(rec["seed"])
            key = (f"{arm}_" if arm else "") + f"{rec['experiment']}_seed_{seed:03d}_{rec['stage']}"
            argv = [str(x) for x in rec["argv"]]
            same = [r for r in plan if r.get("arm") == arm and r["experiment"] == rec["experiment"] and int(r["seed"]) == seed]
            export = next((r for r in same if r["stage"] in ("export", "export_matched_fixed_data")), None)
            fd_stage = next((r for r in same if r["stage"] == "stage_fd_lift"), None)
            data_dir = Path(opt(argv, "--data-dir"))
            base = opt(argv, "--base")
            params = {
                "boxsize": float(opt(argv, "--boxsize", "0.3")),
                "sb_radius": float(opt(argv, "--sb-radius", "1")),
                "r_max": float(opt(argv, "--r-max")),
                "eval_radius": float(opt(argv, "--eval-radius")),
                "segment_lengths": parse_lengths(opt(argv, "--segment-lengths")),
                "n_runs": int(opt(argv, "--n-runs")),
                "seed": int(opt(argv, "--seed")),
                "max_rank": int(opt(argv, "--max-rank", "1")),
            }
            marker = Path(R["root"]) / "_stages" / f"{key}.done"
            meta = data_dir / f"subsegments_{base}_metadata.txt"
            complete = marker.exists() or (meta.exists() and time.time() - meta.stat().st_mtime > 120)
            out_dir = audit_root / lane / exp / f"seed_{seed:03d}"
            runs.append({
                "root_name": R["name"], "family": R["family"], "lane": lane, "arm": arm, "experiment": exp,
                "plan_experiment": rec["experiment"], "seed": seed, "stage": rec["stage"], "stage_key": key,
                "marker": str(marker), "complete": bool(complete), "data_dir": str(data_dir), "base": base,
                "params": params, "argv": argv, "export_argv": None if export is None else [str(x) for x in export["argv"]],
                "export_stage": None if export is None else export["stage"],
                "fd_stage_argv": None if fd_stage is None else [str(x) for x in fd_stage["argv"]],
                "out_dir": str(out_dir),
            })
    runs.sort(key=lambda r: (EXPERIMENT_ORDER.get(r["experiment"], 9), r["lane"], r["seed"]))
    return runs


def read_status(run: dict) -> dict | None:
    p = Path(run["out_dir"]) / "status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def needs_audit(run: dict) -> bool:
    if not run["complete"]:
        return False
    st = read_status(run)
    if st is None:
        return True
    if st.get("status") == "done":
        return False
    return int(st.get("attempts", 0)) < MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# inputs of one run
# ---------------------------------------------------------------------------

def parse_metadata(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def resolve_lift_files(run: dict, meta: dict) -> tuple[Path, Path, list[str]]:
    data_dir = Path(run["data_dir"])
    expected_pos = data_dir / f"{run['base']}_positions.csv"
    expected_tan = data_dir / f"{run['base']}_tangents.csv"
    notes = []
    pos = Path(meta.get("positions", ""))
    tan = Path(meta.get("tangents", ""))
    if not (pos.is_absolute() and pos.exists() and tan.is_absolute() and tan.exists()):
        notes.append(f"metadata lift paths not found on this machine ({meta.get('positions')}); used {expected_pos}")
        pos, tan = expected_pos, expected_tan
    elif pos.resolve() != expected_pos.resolve() or tan.resolve() != expected_tan.resolve():
        notes.append(f"metadata lift paths differ from <data-dir>/<base>: {pos}, {tan}")
    return pos, tan, notes


def load_lift(pos: Path, tan: Path):
    X = np.loadtxt(pos)
    T = np.loadtxt(tan)
    if X.ndim == 1:
        X, T = X[:, None], T[:, None]
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return X, T


def consecutive_bound(X, T, C: float) -> float:
    d = np.maximum(np.linalg.norm(np.diff(X, axis=0), axis=1), C * np.linalg.norm(np.diff(T, axis=0), axis=1))
    return float(d.max())


def count_pairs(X, T, C: float, r: float, window: int | None, block: int = 256) -> int:
    """Number of non-consecutive pairs (i, j), j >= i + 2, with d_C <= r (and j - i <= window - 1)."""
    N = len(X)
    total = 0
    for a in range(0, N, block):
        b = min(N, a + block)
        lo = a + 2
        hi = N if window is None else min(N, b + window - 1)
        if lo >= hi:
            continue
        dp = np.linalg.norm(X[a:b, None, :] - X[None, lo:hi, :], axis=2) if (b - a) * (hi - lo) * X.shape[1] < 4e7 else None
        if dp is None:
            # large block: use the Gram identity to save memory
            xa, xb = X[a:b], X[lo:hi]
            dp = np.sqrt(np.maximum((xa ** 2).sum(1)[:, None] + (xb ** 2).sum(1)[None, :] - 2 * xa @ xb.T, 0))
            ta, tb = T[a:b], T[lo:hi]
            du = C * np.sqrt(np.maximum((ta ** 2).sum(1)[:, None] + (tb ** 2).sum(1)[None, :] - 2 * ta @ tb.T, 0))
        else:
            du = C * np.linalg.norm(T[a:b, None, :] - T[None, lo:hi, :], axis=2)
        D = np.maximum(dp, du)
        I = np.arange(a, b)[:, None]
        J = np.arange(lo, hi)[None, :]
        m = (J >= I + 2) & (D <= r)
        if window is not None:
            m &= (J - I <= window - 1)
        total += int(m.sum())
    return total


def read_grid(heatmap: Path) -> list[float]:
    with open(heatmap) as fh:
        rows = list(csv.reader(fh))
    return [float(r[0]) for r in rows[1:] if r]


def read_heatmap(path: Path) -> tuple[list[int], dict[float, list[int]]]:
    with open(path) as fh:
        rows = list(csv.reader(fh))
    lens = [int(x) for x in rows[0][1:]]
    return lens, {float(r[0]): [int(float(x)) for x in r[1:]] for r in rows[1:] if r}


def heat_row(table: dict[float, list[int]], r: float):
    for k, v in table.items():
        if abs(k - r) <= 1e-12 * max(1.0, abs(r)):
            return v
    return None


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------

def chyll_ground_truth(run: dict) -> dict:
    ex = run["export_argv"] or []
    data_dir = Path(run["data_dir"])
    if run["experiment"] == "rimless":
        gt = {"type": "chyll-tags", "system": "rimless", "n_impacts": int(opt(ex, "--n-impacts", "5")),
              "n_s": int(opt(ex, "--n-s", "50")), "max_time": float(opt(ex, "--max-time", "50.0")),
              "max_step": float(opt(ex, "--max-step", "0.01"))}
    else:
        gt = {"type": "chyll-tags", "system": "compass", "n_impacts": int(opt(ex, "--n-impacts", "10")),
              "n_s": int(opt(ex, "--n-s", "50")), "max_time": float(opt(ex, "--max-time", "5.0")),
              "max_step": float(opt(ex, "--max-step", "0.01")), "phi": float(opt(ex, "--phi", "0.07")),
              "ic_offset": opt(ex, "--ic-offset", "-0.27,0.27,-0.38,-1.09")}
    gt["model"] = opt(ex, "--model")
    gt["config"] = opt(ex, "--config")
    gt["stored_lift"] = str(data_dir / f"{run['base']}.npy")
    if opt(ex, "--tangent-source", "diff") == "vfield":
        gt["note"] = "vfield tangents"
    return gt


def cascade_tags(run: dict, out_dir: Path, pos: Path) -> dict:
    """Ground-truth tags of a cascade lift written by period_doubling/export_latent_lifts.py.

    The exporter does not store piece ids, so the stream is rebuilt here with its own function
    build_augmented_stream from the source trajectory file and the n_s stored in the lift's .npz,
    and checked against the stored piece kinds, the sample count and, after re-encoding with the
    model, the stored positions.
    """
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(CODE / "period_doubling"))
    sys.path.insert(0, str(CODE))
    import export_latent_lifts as ell  # noqa: E402

    ex = run["export_argv"] or []
    runs_dir = Path(opt(ex, "--runs-dir"))
    regime = opt(ex, "--regimes")
    src_data_dir = Path(opt(ex, "--data-dir", str(CASCADE_SOURCE_DIR)))
    model_dir = runs_dir / ell.MODEL_MAP[regime]
    if run["experiment"].endswith("_fd"):
        fa = run["fd_stage_argv"] or []
        lift_dir = Path(opt(fa, "--src-dir"))
        lift_base = opt(fa, "--src-base")
    else:
        lift_dir = Path(run["data_dir"])
        lift_base = run["base"]
    npz = np.load(lift_dir / f"{lift_base}.npz", allow_pickle=False)
    meta = json.loads(str(npz["meta_json"]))
    n_s = int(meta["n_s"])
    kinds_stored = np.asarray(npz["piece_kind"])
    src = src_data_dir / f"compass_{regime}.npz"
    report = lift_dir / f"report_{lift_base}.txt"
    rep = {"lift_dir": str(lift_dir), "lift_base": lift_base, "model_dir": str(model_dir), "n_s": n_s}
    if report.exists():
        m = re.search(r"^source npz: (.+)$", report.read_text(), re.M)
        if m:
            rep["report_source_npz"] = m.group(1).strip()
            cand = Path(rep["report_source_npz"])
            if cand.exists():
                src = cand
            elif (CASCADE_SOURCE_DIR / cand.name).exists():
                src = CASCADE_SOURCE_DIR / cand.name
                rep["source_note"] = "source path of the report not found on this machine; used the file of the same name"
    rep["source_npz"] = str(src)
    ts = ell.load_npz(src)
    x_aug, _v, tags, kinds = ell.build_augmented_stream(ts, n_s)
    Z = np.loadtxt(pos)
    rep["n_samples_tags"] = len(tags)
    rep["n_samples_lift"] = int(Z.shape[0])
    rep["n_samples_npz"] = int(len(kinds_stored))
    rep["length_match"] = bool(len(tags) == Z.shape[0] == len(kinds_stored))
    rep["piece_kind_equal"] = bool(rep["length_match"] and np.array_equal(kinds, kinds_stored))
    if rep["length_match"]:
        nets = ell.load_networks(model_dir)
        z = ell.encode(nets, x_aug)
        rep["max_abs_dev_reencoded_vs_stored_positions"] = float(np.max(np.abs(z - Z)))
    if run["experiment"].endswith("_fd"):
        Zsrc = np.loadtxt(lift_dir / f"{lift_base}_positions.csv")
        rep["fd_positions_equal_source_positions"] = bool(Zsrc.shape == Z.shape and np.array_equal(Zsrc, Z))
    gt_dir = out_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    tags_path = gt_dir / "tags.csv"
    with open(tags_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_index", "piece_kind", "piece_id"])
        for k, (kind, pid) in enumerate(tags, start=1):
            w.writerow([k, "arc" if kind == "arc" else "cylinder", int(pid)])
    (gt_dir / "tags.json").write_text(json.dumps(rep, indent=2))
    ok = rep["length_match"] and rep["piece_kind_equal"] and rep.get("max_abs_dev_reencoded_vs_stored_positions", 1.0) < 1e-4
    if run["experiment"].endswith("_fd"):
        ok = ok and rep["fd_positions_equal_source_positions"]
    if not ok:
        raise RuntimeError(f"cascade ground truth does not match the lift: {json.dumps(rep)}")
    return {"type": "tags_csv", "path": str(tags_path), "report": rep}


# ---------------------------------------------------------------------------
# audit of one run
# ---------------------------------------------------------------------------

def run_julia(script: Path, args: list[str], logfile: Path) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(logfile, "w") as fh:
        proc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(script), *args],
                              stdout=fh, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} failed (exit {proc.returncode}), see {logfile}")
    return time.time() - t0


def call_run_audit(descriptor: Path, out_root: Path, skip_t3: bool, force: bool, logfile: Path) -> None:
    """run_audit.main() in this process (one Python process at a time), stdout to a log."""
    sys.path.insert(0, str(TOOLS))
    import run_audit  # noqa: E402
    argv = ["run_audit.py", "--descriptor", str(descriptor), "--out-root", str(out_root)]
    if skip_t3:
        argv.append("--skip-t3")
    if force:
        argv.append("--force")
    old = sys.argv
    buf = io.StringIO()
    try:
        sys.argv = argv
        with redirect_stdout(buf):
            rc = run_audit.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int):
            buf.write(f"\nSystemExit: {e.code}\n")
    finally:
        sys.argv = old
        logfile.write_text(buf.getvalue())
    if rc not in (0, None):
        raise RuntimeError(f"run_audit.py failed (exit {rc}), see {logfile}")


def t3_args(D: dict, heat: str, starts: str, births: str, edges: Path | None, t3_dir: Path) -> list[str]:
    """The T3 arguments of run_audit.py, for the windowed copy."""
    modes = D.get("modes", "curve,split,cloud")
    if edges is None:
        modes = ",".join(m for m in modes.split(",") if m != "split")
    args = ["--positions", D["positions"], "--tangents", D["tangents"], "--boxsize", str(D["boxsize"]),
            "--sb-radius", str(D["sb_radius"]), "--stride", str(D.get("stride", 1)), "--r-max", str(D["r_max"]),
            "--grid-heatmap", heat, "--report-radii", ",".join(str(r) for r in D["report_radii"]), "--starts", starts,
            "--modes", modes, "--field", str(D.get("field", 2)), "--package-check", str(D.get("package_check", 20)),
            "--tri-samples", str(D.get("tri_samples", 1000)), "--out-dir", str(t3_dir), "--label", D["label"]]
    if edges is not None:
        args += ["--edges", str(edges)]
    if Path(births).exists():
        args += ["--stored-births", births]
    for key, flag in (("edge_maps", "--edge-maps"), ("edge_max", "--edge-max"), ("ext_r_max", "--ext-r-max"),
                      ("ext_subdivisions", "--ext-subdivisions"), ("lengths", "--lengths"), ("max_runs", "--max-runs"),
                      ("max_rank", "--max-rank")):
        if key in D:
            args += [flag, str(D[key])]
    if "tri_radii" in D:
        args += ["--tri-radii", ",".join(str(r) for r in D["tri_radii"])]
    return args


def audit_run(run: dict, audit_root: Path = AUDIT_ROOT, test: dict | None = None) -> dict:
    """Audit one complete signature run; returns the status dict (also written to status.json)."""
    test = test or {}
    out = Path(run["out_dir"])
    guard_output(out, audit_root)
    out.mkdir(parents=True, exist_ok=True)
    prev = read_status(run) or {}
    attempts = int(prev.get("attempts", 0)) + 1
    status = {"status": "running", "attempts": attempts, "started": now(), "run": run, "test": test, "notes": []}
    (out / "status.json").write_text(json.dumps(status, indent=2))
    try:
        _audit(run, out, status, test)
        status["status"] = "done"
    except Exception as e:  # recorded, retried once in a later cycle
        status["status"] = "failed"
        status["error"] = f"{type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc()
    status["finished"] = now()
    (out / "status.json").write_text(json.dumps(status, indent=2, default=str))
    return status


def _audit(run: dict, out: Path, status: dict, test: dict) -> None:
    P = run["params"]
    data_dir = Path(run["data_dir"])
    prefix = f"subsegments_{run['base']}"
    meta_path = data_dir / f"{prefix}_metadata.txt"
    meta = parse_metadata(meta_path)
    status["stored_metadata"] = meta
    pos, tan, notes = resolve_lift_files(run, meta)
    status["notes"] += notes
    # consistency of the stored run with its plan record
    checks = {
        "boxsize": math.isclose(float(meta["boxsize"]), P["boxsize"]),
        "sb_radius": math.isclose(float(meta["sb_radius"]), P["sb_radius"]),
        "r_max": math.isclose(float(meta["r_max"]), P["r_max"]),
        "eval_radius": math.isclose(float(meta["eval_radius"]), P["eval_radius"]),
        "n_runs": int(meta["n_runs"]) == P["n_runs"],
        "segment_lengths": [int(x) for x in meta["segment_lengths"].split(",")] == P["segment_lengths"],
    }
    status["metadata_matches_plan"] = checks
    if not all(checks.values()):
        status["notes"].append(f"stored metadata differs from the plan record: {checks}; the metadata values are used")
    boxsize = float(meta["boxsize"])
    sb_radius = float(meta["sb_radius"])
    sb_out = int(sb_radius) if float(sb_radius).is_integer() else sb_radius
    r_max = float(meta["r_max"])
    eval_r = float(meta["eval_radius"])
    lengths = [int(x) for x in meta["segment_lengths"].split(",")]
    beta1 = int(meta["beta1_Y"])
    C = boxsize * sb_radius
    heat = data_dir / f"{prefix}_rank_heatmap_rank0.csv"
    grid = read_grid(heat)

    # ground truth
    if run["experiment"] in ("rimless", "phi007"):
        gt = chyll_ground_truth(run)
    else:
        gt = cascade_tags(run, out, pos)
    status["ground_truth"] = gt

    # bound, ext grid, pair counts
    X, T = load_lift(pos, tan)
    N, d = X.shape
    bound = consecutive_bound(X, T, C)
    status["numpy_bound"] = bound
    ext = {}
    if max(grid) <= bound:
        step = round(boxsize / 60, 10)
        n = int(math.floor(bound / step)) + 2
        ext = {"ext_r_max": round(n * step, 10), "ext_subdivisions": n + 1}
    edge_max = max([max(grid), eval_r, r_max] + ([ext["ext_r_max"]] if ext else []))
    W = max(lengths)
    per_edge = 260 + 16 * max(beta1, 1)
    cap = int(EDGE_BYTES_BUDGET / per_edge)
    counts = {"edge_max": edge_max, "window": W, "cap_edges": cap}
    counts["window_pairs"] = count_pairs(X, T, C, edge_max, W)
    if N <= 4000:
        counts["global_pairs"] = count_pairs(X, T, C, edge_max, None)
    if "global_pairs" in counts and counts["global_pairs"] + N <= cap:
        variant = "tool"
    elif counts["window_pairs"] + N <= cap:
        variant = "window"
    elif ext:
        counts["window_pairs_stored_grid"] = count_pairs(X, T, C, max([max(grid), eval_r, r_max]), W)
        if counts["window_pairs_stored_grid"] + N <= cap:
            variant = "window"
            status["notes"].append(f"ext grid to {ext['ext_r_max']} dropped: {counts['window_pairs']} pairs above the memory cap {cap}")
            ext = {}
        else:
            variant = "none"
    else:
        variant = "none"
    status["pair_counts"] = counts
    status["t3_variant"] = variant

    D = {"label": "audit", "positions": str(pos), "tangents": str(tan), "boxsize": boxsize, "sb_radius": sb_out,
         "stride": 1, "r_max": r_max, "report_radii": [eval_r], "stored_dir": str(data_dir), "stored_prefix": prefix,
         "field": 2, "ground_truth": {k: v for k, v in gt.items() if k != "report"}, "package_check": 20,
         "tri_samples": 1000, "tri_radii": sorted({eval_r, r_max})}
    D.update(ext)
    for k in ("lengths", "max_runs"):
        if k in test:
            D[k] = test[k]
    if "package_check" in test:
        D["package_check"] = test["package_check"]
    desc = out / "descriptor.json"
    desc.write_text(json.dumps(D, indent=2))
    audit_dir = out / "audit"
    force = audit_dir.exists() and any(audit_dir.iterdir())
    t0 = time.time()
    call_run_audit(desc, out, skip_t3=(variant != "tool"), force=force, logfile=out / "run_audit.log")
    status["timings_s"] = {"run_audit": time.time() - t0}
    edges = audit_dir / "edges_stride1.csv"
    t3_dir = audit_dir / "T3"
    if variant == "window":
        t3_dir = audit_dir / "T3_window"
        args = t3_args(D, str(heat), str(data_dir / f"{prefix}_segment_starts.csv"),
                       str(data_dir / f"{prefix}_birth_summary.csv"), edges if edges.exists() else None, t3_dir)
        args += ["--window", str(W)]
        status["timings_s"]["T3_window"] = run_julia(WINDOW_T3, args, audit_dir / "T3_window.log")
    status["t3_dir"] = str(t3_dir) if variant != "none" else None
    if variant == "none":
        status["notes"].append(f"T3 not run: {counts} exceeds the memory cap; split and cloud ranks are missing (pending)")

    # first radius above the bound among the stored and the ext grid
    s1 = json.loads((audit_dir / "T1" / "consecutive_summary.json").read_text())
    pkg_bound = float(s1["max_consecutive_distance_package"])
    ext_grid = list(np.linspace(0.0, ext["ext_r_max"], ext["ext_subdivisions"])) if ext else []
    above = sorted([(r, "stored") for r in grid if r > pkg_bound] + [(float(r), "ext") for r in ext_grid if r > pkg_bound])
    status["first_radius_above_bound"] = None if not above else {"radius": above[0][0], "grid": above[0][1]}

    # independent check of T3 (literal map), 30 stored segments
    if variant != "none" and not test.get("skip_independent"):
        radii = [eval_r] + ([above[0][0]] if above else [])
        args = ["--positions", str(pos), "--tangents", str(tan), "--boxsize", str(boxsize), "--sb-radius", str(sb_out),
                "--stride", "1", "--r-max", str(r_max), "--r-pkg", str(r_max),
                "--starts", str(data_dir / f"{prefix}_segment_starts.csv"), "--radii", ",".join(str(r) for r in radii),
                "--field", "2", "--t3-dir", str(t3_dir), "--t3-suffix", "_literal", "--n-segments", "30",
                "--out", str(out / "independent_check.json")]
        if edges.exists():
            args += ["--edges", str(edges)]
        for k, flag in (("lengths", "--lengths"), ("max_runs", "--max-runs")):
            if k in test:
                args += [flag, str(test[k])]
        status["timings_s"]["independent_check"] = run_julia(INDEPENDENT, args, out / "independent_check.log")

    status["results"] = collect_results(run, out, status, meta, grid, ext_grid, beta1)


# ---------------------------------------------------------------------------
# results of one audited run
# ---------------------------------------------------------------------------

def onset_final(counts: list[int], lens: list[int], n: list[int]) -> dict:
    """Headline numbers of the E5 summary (run_multiseed_ensemble.summarize): first segment length
    whose rank-1 fraction is >= 0.95, and the rank-1 fraction at the longest length."""
    onset = None
    for L, c, m in zip(lens, counts, n):
        if m and c / m >= 0.95:
            onset = L
            break
    return {"rank1_onset_95pct": onset, "final_rank1_fraction": counts[-1] / n[-1] if n[-1] else None,
            "rank1_counts": counts}


def class_maxima(t1_dir: Path) -> dict:
    groups: dict[str, list[tuple[float, float, float]]] = {}
    with open(t1_dir / "consecutive_distances.csv") as fh:
        for row in csv.DictReader(fh):
            v = (float(row["d_C"]), float(row["position_part"]), float(row["direction_part"]))
            groups.setdefault(row["class"], []).append(v)
            if row.get("subclass"):
                groups.setdefault(row["subclass"], []).append(v)
            groups.setdefault("all", []).append(v)
    out = {}
    for g, vals in groups.items():
        a = np.array(vals)
        k = int(np.argmax(a[:, 0]))
        out[g] = {"n": len(vals), "d_C_max": float(a[k, 0]), "position_at_argmax": float(a[k, 1]),
                  "direction_at_argmax": float(a[k, 2]), "position_max": float(a[:, 1].max()),
                  "direction_max": float(a[:, 2].max()), "d_C_min": float(a[:, 0].min())}
    return out


def collect_results(run: dict, out: Path, status: dict, meta: dict, grid: list[float], ext_grid: list[float], beta1: int) -> dict:
    data_dir = Path(run["data_dir"])
    prefix = f"subsegments_{run['base']}"
    audit_dir = out / "audit"
    s1 = json.loads((audit_dir / "T1" / "consecutive_summary.json").read_text())
    res = {"n_samples": s1["n_samples"], "dim": s1["dim"], "stride": s1["stride"], "C": s1["C"],
           "boxsize": float(meta["boxsize"]), "sb_radius": float(meta["sb_radius"]), "beta1_Y_stored": beta1,
           "bound": s1["max_consecutive_distance_package"], "n_consecutive_pairs": s1["n_consecutive_pairs"],
           "consecutive_min": s1["consecutive_d_C_min"], "consecutive_median": s1["consecutive_d_C_median"],
           "smallest_stored_radius_above_bound": s1["smallest_grid_radius_above_bound"],
           "stored_grid_max": max(grid), "ext_grid_max": max(ext_grid) if ext_grid else None,
           "class_maxima": class_maxima(audit_dir / "T1"), "first_radius_above_bound": status["first_radius_above_bound"]}
    # affected segments
    aff: dict[float, list[tuple[int, int, int]]] = {}
    with open(audit_dir / "T1" / "segments_affected.csv") as fh:
        for row in csv.DictReader(fh):
            aff.setdefault(float(row["radius"]), []).append((int(row["segment_length"]), int(row["n_segments"]), int(row["n_affected"])))
    # stored ranks
    stored_lens, stored_r1 = [], []
    with open(data_dir / f"{prefix}_rank_at_radius.csv") as fh:
        for row in csv.DictReader(fh):
            stored_lens.append(int(row["segment_length"]))
            stored_r1.append(int(row["rank1"]))
    n_runs = int(meta["n_runs"])
    t3_dir = Path(status["t3_dir"]) if status.get("t3_dir") else None
    s3 = json.loads((t3_dir / "modes_summary.json").read_text()) if t3_dir else None
    if s3 is not None:
        res["beta1_Y_T3"] = s3["beta1_Y"]
        res["n_edges_mapped"] = s3["n_edges_consecutive"] + s3["n_edges_other"]
        res["n_edges_annotation_differs_between_maps"] = s3["n_edges_annotation_differs_between_maps"]
        res["n_unmapped_edges"] = s3["n_unmapped_edges"]
        v = s3.get("validation", {})
        res["validation"] = {
            "curve_vs_stored_births": {k: v["curve_vs_stored_births"][k] for k in ("n_segments", "n_identical_births")} if "curve_vs_stored_births" in v else None,
            "curve_vs_stored_heatmap_files": {k: {"cells": x["cells_compared"], "differing": x["cells_differing"]} for k, x in v.get("curve_vs_stored_heatmap_files", {}).items()},
            "package_direct": {k: v["package_direct"][k] for k in ("n_checked", "n_package_equals_stored", "n_package_equals_curve_mode")} if "package_direct" in v else None,
        }
    ic = out / "independent_check.json"
    if ic.exists():
        j = json.loads(ic.read_text())
        res["independent_check"] = {k: j.get(k) for k in ("n_segments", "radii", "comparisons", "differing", "box_distance_ge2")}
        res["independent_check"]["antisymmetry"] = {k: {kk: vv for kk, vv in v.items() if kk.startswith("n_")} for k, v in j.get("antisymmetry", {}).items()}
    variants = s3["variants"] if s3 else []
    nseg = status.get("test", {}).get("max_runs", n_runs)
    dcons = []
    with open(audit_dir / "T1" / "consecutive_distances.csv") as fh:
        for row in csv.DictReader(fh):
            dcons.append(float(row["d_C"]))
    dcons = np.array(dcons)

    def t3_counts(vname: str, r: float):
        if t3_dir is None:
            return None
        for gname, g in (("grid", grid), ("ext", ext_grid)):
            if any(abs(x - r) <= 1e-12 for x in g):
                f = t3_dir / f"rank_heatmap_{vname}_{gname}_rank1.csv"
                if f.exists():
                    lens, tab = read_heatmap(f)
                    row = heat_row(tab, r)
                    if row is not None:
                        return lens, row
        f = t3_dir / f"rank_at_radius_{vname}.csv"
        if f.exists():
            lens, row = [], []
            with open(f) as fh:
                for x in csv.DictReader(fh):
                    if abs(float(x["radius"]) - r) <= 1e-12:
                        lens.append(int(x["segment_length"]))
                        row.append(int(x["rank1"]))
            if lens:
                return lens, row
        return None

    def stored_counts(r: float):
        if abs(r - float(meta["eval_radius"])) <= 1e-12:
            return stored_lens, stored_r1
        f = data_dir / f"{prefix}_rank_heatmap_rank1.csv"
        lens, tab = read_heatmap(f)
        row = heat_row(tab, r)
        return None if row is None else (lens, row)

    radii = [float(meta["eval_radius"])]
    fa = status["first_radius_above_bound"]
    if fa is not None:
        radii.append(float(fa["radius"]))
    per_radius = []
    for r in radii:
        rv = s1["reported_radii"].get(str(r)) or next((x for k, x in s1["reported_radii"].items() if abs(float(k) - r) <= 1e-12), None)
        entry = {"radius": r, "kind": "reported" if r == radii[0] else "first_above_bound"}
        if rv is not None:
            entry["package_violations"] = rv["package_violations"]
            entry["below_bound"] = rv["below_bound"]
            entry["violations_per_class"] = rv.get("per_class")
        else:
            # not a T1 radius (ext grid): the same count, #{k : d_C(p_k, p_k+1) >= r}, from T1's per-edge file
            entry["package_violations"] = int((dcons >= r).sum())
            entry["violations_source"] = "T1 consecutive_distances.csv"
            entry["below_bound"] = r <= res["bound"]
        a = next((x for k, x in aff.items() if abs(k - r) <= 1e-12), None)
        if a is not None:
            entry["segments_affected"] = {"n_segments": sum(x[1] for x in a), "n_affected": sum(x[2] for x in a),
                                          "fraction_min_over_lengths": min(x[2] / x[1] for x in a if x[1]),
                                          "fraction_max_over_lengths": max(x[2] / x[1] for x in a if x[1])}
        sc = stored_counts(r)
        if sc is not None:
            entry["stored"] = onset_final(sc[1], sc[0], [n_runs] * len(sc[0]))
        modes = {}
        for vname in variants:
            c = t3_counts(vname, r)
            if c is not None:
                modes[vname] = onset_final(c[1], c[0], [nseg] * len(c[0]))
        entry["modes"] = modes
        per_radius.append(entry)
    res["per_radius"] = per_radius
    res["classification"] = classify(per_radius[0], modes_available=bool(variants))
    return res


def classify(entry: dict, modes_available: bool) -> dict:
    """(a) radius above the bound; (b) below the bound and the headline (rank-1 onset at 95% and final
    rank-1 fraction) reproduced by mode split or cloud with the package's literal edge map; (c) below
    the bound and reproduced by neither."""
    if not entry.get("below_bound", True):
        return {"class": "a", "text": "(a) radius above the bound; the curve hypothesis holds"}
    st = entry.get("stored")
    if st is None or not modes_available:
        return {"class": "unknown", "text": "flagged: below the bound; split and cloud ranks not available"}
    rep, exact, cor = [], [], []
    for mode in ("split", "cloud"):
        m = entry["modes"].get(f"{mode}_literal")
        if m is None:
            continue
        if m["rank1_onset_95pct"] == st["rank1_onset_95pct"] and m["final_rank1_fraction"] == st["final_rank1_fraction"]:
            rep.append(mode)
            if m["rank1_counts"] == st["rank1_counts"]:
                exact.append(mode)
        mc = entry["modes"].get(f"{mode}_corrected")
        if mc is not None and mc["rank1_onset_95pct"] == st["rank1_onset_95pct"] and mc["final_rank1_fraction"] == st["final_rank1_fraction"]:
            cor.append(mode)
    no_rank1 = not any(st["rank1_counts"])
    if rep:
        return {"class": "b", "modes": rep, "exact_counts": exact, "corrected_map_modes": cor, "stored_has_no_rank1": no_rank1,
                "text": f"flagged (b): below the bound, headline reproduced without bridged edges by {', '.join(rep)}"
                        + (f" (rank-1 counts equal at every length: {', '.join(exact)})" if exact else " (rank-1 counts differ at some length)")
                        + (" (the stored run has no rank-1 segment at this radius)" if no_rank1 else "")}
    return {"class": "c", "corrected_map_modes": cor,
            "text": "flagged (c): below the bound, the headline depends on bridged consecutive edges (neither split nor cloud reproduces it)"}
