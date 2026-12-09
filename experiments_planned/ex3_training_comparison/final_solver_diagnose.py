"""Diagnosis of the solver recheck (2026-11-19): where the RK4 error on trained models comes from.

Same models, start states and reference as ``final_solver_recheck.py`` (16 start states drawn with
``numpy.random.default_rng(0)`` from the Ex3 training set of the slope, 100 steps of tau, reference dopri5 at rtol 1e-9
and atol 1e-11 on a float64 copy of the field). Variants, each against that reference:
- RK4 at step 0.01 in float32 (the training solver) and in float64 (truncation error without float32 rounding);
- RK4 at step 0.005 in float32 and float64;
- the reference itself recomputed at rtol 1e-11, atol 1e-13 (accuracy of the reference);
- one-step errors: RK4 at 0.01 over one interval tau started from the reference state at every step, against the
  reference at the next step (local error, without amplification along the rollout);
- the error at steps 20, 50 and 99 (growth along the rollout).
All errors are the largest latent norm error over the 16 rollouts, relative to the latent scale of the reference.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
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
from psi_system import SLOPE_BY_LABEL  # noqa: E402
from final_solver_recheck import _Func  # noqa: E402


def diagnose(model, trajs, phi, theta_input=False, n_batch=16):
    cfg = model.cfg
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(trajs), size=n_batch)
    x0 = np.stack([trajs[i].states[rng.integers(0, len(trajs[i]) - 100)] for i in idx])
    if theta_input:
        x0[:, :2] -= phi
    field = model.field(phi)
    f32 = _Func(field)
    f64 = _Func(copy.deepcopy(field).double())
    out = {}
    with torch.no_grad():
        z0 = model.nets.encoder(torch.as_tensor(x0, dtype=torch.float32))
        t = torch.linspace(0.0, 99 * cfg.tau, 100)
        ref = odeint(f64, z0.double(), t.double(), method="dopri5", rtol=1e-9, atol=1e-11)
        scale = float(ref.std(dim=(0, 1)).norm())
        out["latent_scale_std_norm"] = scale

        def rel(z):
            e = (z.double() - ref).norm(dim=-1)
            return {"max": float(e.max() / scale), "at_step_20": float(e[20].max() / scale),
                    "at_step_50": float(e[50].max() / scale), "at_step_99": float(e[99].max() / scale)}

        out["rk4_0p01_float32"] = rel(odeint(f32, z0, t, method="rk4", options={"step_size": 0.01}))
        out["rk4_0p01_float64"] = rel(odeint(f64, z0.double(), t.double(), method="rk4", options={"step_size": 0.01}))
        out["rk4_0p005_float32"] = rel(odeint(f32, z0, t, method="rk4", options={"step_size": 0.005}))
        out["rk4_0p005_float64"] = rel(odeint(f64, z0.double(), t.double(), method="rk4", options={"step_size": 0.005}))
        out["reference_rtol1e-11_vs_1e-9"] = rel(odeint(f64, z0.double(), t.double(), method="dopri5",
                                                        rtol=1e-11, atol=1e-13))
        # One-step (local) errors from the reference states.
        starts = ref[:-1].reshape(-1, ref.shape[-1])
        t1 = torch.tensor([0.0, cfg.tau], dtype=torch.float64)
        nxt = ref[1:].reshape(-1, ref.shape[-1])
        for name, fn, dt in (("rk4_0p01_float32", f32, torch.float32), ("rk4_0p01_float64", f64, torch.float64)):
            z1 = odeint(fn, starts.to(dt), t1.to(dt), method="rk4", options={"step_size": 0.01})[-1]
            out[f"one_step_{name}"] = float((z1.double() - nxt).norm(dim=-1).max() / scale)
        # Largest field speed along the reference, as a scale for stiffness.
        sp = f64(None, ref.reshape(-1, ref.shape[-1])).norm(dim=-1)
        out["field_speed_max"] = float(sp.max())
        out["field_speed_median"] = float(sp.median())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"{a.out_dir} exists and is not empty")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    runs = a.out_root / "runs"
    rows = []
    trajs, _ = load_dataset(a.out_root / "benchmark_2026-11-18" / "data", "phi007", "train")
    r = diagnose(load_archived("phi007"), trajs, SLOPE_BY_LABEL["phi007"].phi, theta_input=True)
    rows.append({"model": "archived phi007 (benchmark data, w_v = 0)", **r})
    print(json.dumps(rows[-1]), flush=True)
    cache = {}
    for arm, lab, d in (("joint", "phi_1", runs / "joint" / "seed_001"),
                        ("independent", "phi_1", runs / "independent" / "phi_1" / "seed_001"),
                        ("pc", "phi_1", runs / "pc" / "phi_1" / "seed_001"),
                        ("independent", "phi007", runs / "independent" / "phi007" / "seed_001")):
        if lab not in cache:
            cache[lab] = load_dataset(a.out_root / "data", lab, "train")[0]
        r = diagnose(load_run(d), cache[lab], SLOPE_BY_LABEL[lab].phi)
        rows.append({"model": f"{arm} {lab} seed 1", "run_dir": str(d), **r})
        print(json.dumps(rows[-1]), flush=True)
    (a.out_dir / "solver_diagnosis.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
