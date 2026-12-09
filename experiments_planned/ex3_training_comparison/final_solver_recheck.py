"""Solver recheck on trained Ex3 models (review item O2 of the implementation review, 2026-11-19).

The benchmark rule (``benchmark.py``, ``solver_accuracy``) accepted RK4 at step 0.01 without the adjoint because its
largest latent error over 100 steps, against the same field in double precision integrated by dopri5 at rtol 1e-9
(atol 1e-11), was below 1e-3 relative to the latent scale (the norm of the per-coordinate standard deviation of the
reference rollout), on 16 start states of one field (the archived 0.07 rad model, w_v = 0). Here the same check is
repeated, with the same construction (``numpy.random.default_rng(0)``, 16 trajectories, a start state at least 100
steps before the end, 100 steps of tau, float32 RK4 with ``options={"step_size": 0.01}`` as in training), on the trained
models of this experiment (w_v = 1): every slope of the seed-1 joint model, of the seed-1 independent arm and of the
seed-1 predictor-corrector chain. The start states are drawn from the Ex3 training set of the slope (hash-checked by
``load_dataset``). As a check of this script, the archived 0.07 rad model on the benchmark's own data must reproduce
the stored benchmark numbers. The dopri5 setting of chyll_v2 (rtol 1e-5, atol 1e-6, float32) is reported alongside.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ex3_data import load_dataset  # noqa: E402
from ex3_models import load_archived, load_run  # noqa: E402
from psi_system import SLOPE_BY_LABEL, SLOPE_ORDER  # noqa: E402

RULE = 1e-3


class _Func(torch.nn.Module):
    def __init__(self, field):
        super().__init__()
        self.field = field

    def forward(self, t, z):
        return self.field(z)


def check(model, trajs, phi, n_batch=16, theta_input=False):
    cfg = model.cfg
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(trajs), size=n_batch)
    x0 = np.stack([trajs[i].states[rng.integers(0, len(trajs[i]) - 100)] for i in idx])
    if theta_input:
        x0[:, :2] -= phi
    field = model.field(phi)
    func = _Func(field)
    func64 = _Func(copy.deepcopy(field).double())
    with torch.no_grad():
        z0 = model.nets.encoder(torch.as_tensor(x0, dtype=torch.float32))
        t = torch.linspace(0.0, 99 * cfg.tau, 100)
        t0 = time.time()
        ref = odeint(func64, z0.double(), t.double(), method="dopri5", rtol=1e-9, atol=1e-11)
        t_ref = time.time() - t0
        scale = float(ref.std(dim=(0, 1)).norm())
        out = {"latent_scale_std_norm": scale, "reference_seconds": t_ref}
        runs = {
            "rk4_0p01_float32 (training solver)": lambda: odeint(func, z0, t, method="rk4", options={"step_size": 0.01}),
            "rk4_0p025_float32": lambda: odeint(func, z0, t, method="rk4", options={"step_size": 0.025}),
            "dopri5_rtol1e-5_float32 (chyll_v2 default)": lambda: odeint(func, z0, t, method="dopri5",
                                                                         rtol=cfg.ode_rtol, atol=cfg.ode_atol),
        }
        for name, f in runs.items():
            z = f()
            err = (z.double() - ref).norm(dim=-1)
            out[name] = {"max_latent_error": float(err.max()), "max_relative_to_scale": float(err.max() / scale),
                         "mean_latent_error": float(err.mean()),
                         "max_relative_error_at_step_99": float(err[-1].max() / scale)}
        r = out["rk4_0p01_float32 (training solver)"]["max_relative_to_scale"]
        out["rk4_0p01_passes_rule_1e-3"] = bool(r < RULE)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"{a.out_dir} exists and is not empty")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    runs = a.out_root / "runs"
    report = {"rule": f"max latent error over 100 steps relative to the latent scale below {RULE}", "rows": []}
    # Script check: archived 0.07 rad model on the benchmark's data, against benchmark_2026-11-18b/benchmark.json.
    bdata = a.out_root / "benchmark_2026-11-18" / "data"
    trajs, _ = load_dataset(bdata, "phi007", "train")
    arch = load_archived("phi007")
    res = check(arch, trajs, SLOPE_BY_LABEL["phi007"].phi, theta_input=True)
    stored = json.loads((a.out_root / "benchmark_2026-11-18b" / "benchmark.json").read_text())["solver_accuracy_trained_phi007"]
    res["stored_benchmark"] = stored
    res["reproduces_stored_rk4_0p01"] = abs(res["rk4_0p01_float32 (training solver)"]["max_relative_to_scale"]
                                            - stored["rk4_0p01"]["max_relative_to_scale"]) < 1e-9
    report["script_check_archived_phi007"] = res
    print(json.dumps({"script_check": res["reproduces_stored_rk4_0p01"]}), flush=True)
    sd = f"seed_{a.seed:03d}"
    models = [("joint", lab, runs / "joint" / sd) for lab in SLOPE_ORDER]
    models += [("independent", lab, runs / "independent" / lab / sd) for lab in SLOPE_ORDER]
    models += [("pc", lab, runs / "pc" / lab / sd) for lab in SLOPE_ORDER[1:]]
    cache = {}
    for arm, lab, d in models:
        if lab not in cache:
            cache[lab] = load_dataset(a.out_root / "data", lab, "train")[0]
        m = load_run(d)
        side = json.loads((d / "ex3_run.json").read_text())
        res = check(m, cache[lab], SLOPE_BY_LABEL[lab].phi)
        row = {"arm": arm, "slope": lab, "seed": a.seed, "run_dir": str(d), "model_sha256": m.sha256,
               "w_v": side["loss"]["w_v"], **res}
        report["rows"].append(row)
        print(json.dumps({"arm": arm, "slope": lab,
                          "rk4_0p01_rel": res["rk4_0p01_float32 (training solver)"]["max_relative_to_scale"],
                          "dopri5_default_rel": res["dopri5_rtol1e-5_float32 (chyll_v2 default)"]["max_relative_to_scale"]}),
              flush=True)
    rk = [r["rk4_0p01_float32 (training solver)"]["max_relative_to_scale"] for r in report["rows"]]
    report["summary"] = {"n_models": len(rk), "rk4_0p01_max_relative_min": min(rk), "rk4_0p01_max_relative_max": max(rk),
                         "all_pass_rule": all(r["rk4_0p01_passes_rule_1e-3"] for r in report["rows"])}
    (a.out_dir / "solver_recheck.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
