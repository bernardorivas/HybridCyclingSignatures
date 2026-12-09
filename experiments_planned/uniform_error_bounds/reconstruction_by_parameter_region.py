"""Reconstruction error |D(E(x)) - x| on K1 by parameter region.

The regions are the arcs restricted to flow time at least t0 after the arc start and the cylinders restricted to s at most s0. For each region, the maximum over a net of mesh delta plus L_f delta bounds the supremum over the region, with L_f = 1 + L_D L_E. The thresholds default to multiples of the model step tau = 0.05 (t0 = tau, 2 tau, 4 tau and s0 = 1 - tau, 1 - 2 tau, 1/2).

This script is independent of uniform_error_bounds.py: the networks are the chyll_v2 modules in float64, the trajectory is integrated here (DOP853, rtol 1e-13, atol 1e-14), and the net is uniform in time on each arc with a step fixed by the largest speed of that arc. It also reports the raw and quotient-aware maxima over the whole net.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/reconstruction_by_parameter_region.py --system compass --delta 1e-6 --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.special import erf

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.config import CHyLLv2Config  # noqa: E402
from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402

SPEC = {
    "rimless": dict(run="rimless_wheel_phaseB_finetune", n_impacts=5, max_time=50.0),
    "compass": dict(run="compass_gait_phi007", n_impacts=10, max_time=5.0),
}
NO_MM = "donot_use_mm_for_euclid_dist"
GELU_SUP = 0.5 * (1.0 + float(erf(1.0))) + 1.0 / (math.e * math.sqrt(math.pi))


def lipschitz(state, name, skip):
    keys = sorted((k for k in state if k.startswith(name + ".mlp.") and k.endswith(".weight")), key=lambda k: int(k.split(".")[2]))
    norms = [float(np.linalg.norm(state[k].numpy().astype(np.float64), 2)) * (1.0 + 1e-9) for k in keys]
    return skip + GELU_SUP ** (len(keys) - 1) * float(np.prod(norms))


def integrate(system, x0, n_arcs, max_time):
    arcs, x = [], np.array(x0, dtype=np.float64)
    for _ in range(n_arcs):
        event = lambda t, y: system.is_guard_hit(t, y)  # noqa: E731
        event.terminal = True
        event.direction = system.guard_direction
        sol = solve_ivp(lambda t, y: system.base_vector_field(y), (0.0, max_time), x, method="DOP853", rtol=1e-13, atol=1e-14, events=event, dense_output=True)
        if sol.status != 1:
            raise RuntimeError("no impact")
        g = sol.y[:, -1].copy()
        r = np.asarray(system.reset_map(g), dtype=np.float64)
        arcs.append(dict(sol=sol.sol, T=float(sol.t[-1]), g=g, r=r))
        x = r.copy()
    return arcs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(SPEC), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=1e-6)
    parser.add_argument("--t0", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    parser.add_argument("--s0", type=float, nargs="+", default=[1.0, 0.95, 0.9, 0.5])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory-gb", type=float, default=2.0)
    parser.add_argument("--chunk", type=int, default=65536)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb * 2**30 / total))
    t_start = time.time()

    spec = SPEC[args.system]
    run_dir = CODE_ROOT / "chyll_v2" / "runs" / spec["run"]
    payload = json.loads((run_dir / "config.json").read_text())
    allowed = {f.name for f in fields(CHyLLv2Config)}
    cfg = CHyLLv2Config(**{k: v for k, v in payload.items() if k in allowed})
    state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    module = CHyLLv2Networks(cfg).double()
    module.load_state_dict(state)
    module.eval().to(device)
    L_E, L_D = lipschitz(state, "encoder", 1.0), lipschitz(state, "decoder", 1.0)
    L_f = 1.0 + L_D * L_E

    if args.system == "rimless":
        system, x0 = RimlessWheel(), np.array([-0.2, 0.54])
    else:
        system, x0 = CompassGait(phi=0.07), np.array([-0.07 - 0.27, -0.07 + 0.27, -0.38, -1.09])
    n_impacts = spec["n_impacts"]
    arcs = integrate(system, x0, n_impacts, spec["max_time"])
    top = torch.tensor(np.array([np.append(a["g"], 1.0) for a in arcs]), device=device)
    bot = torch.tensor(np.array([np.append(a["r"], 0.0) for a in arcs]), device=device)

    arc_max = {t0: (-math.inf, None) for t0 in args.t0}
    cyl_max = {s0: (-math.inf, None) for s0 in args.s0}
    whole = dict(raw=(-math.inf, None), quotient=(-math.inf, None))
    max_chord, n_points = 0.0, 0

    def update(record, key, values, piece, params):
        if values.numel() == 0:
            return
        v, i = values.max(0)
        if v.item() > record[key][0]:
            record[key] = (v.item(), [piece, float(params[i])])

    for j in range(n_impacts):
        for kind in ("arc", "cyl"):
            if kind == "arc":
                probe = np.linspace(0.0, arcs[j]["T"], 20001)
                speed = np.linalg.norm(np.diff(arcs[j]["sol"](probe).T, axis=0), axis=1) / np.diff(probe)
                step = 2.0 * args.delta / (1.01 * speed.max())
                params = np.linspace(0.0, arcs[j]["T"], int(math.ceil(arcs[j]["T"] / step)) + 1)
            else:
                params = np.linspace(0.0, 1.0, int(math.ceil(1.0 / (2.0 * args.delta))) + 1)
            spacing = float(params[1] - params[0])
            piece = f"{kind}{j}"
            last = None
            for start in range(0, len(params), args.chunk):
                par = params[start : start + args.chunk]
                if kind == "arc":
                    x_np = np.hstack([arcs[j]["sol"](par).T, np.zeros((len(par), 1))])
                else:
                    x_np = np.hstack([np.tile(arcs[j]["g"], (len(par), 1)), par[:, None]])
                x = torch.tensor(x_np, device=device)
                t = torch.tensor(par, device=device)
                if len(par) > 1:
                    max_chord = max(max_chord, (x[1:] - x[:-1]).norm(dim=1).max().item())
                if last is not None:
                    max_chord = max(max_chord, (x[0] - last).norm().item())
                last = x[-1].clone()
                rec = module.decoder(module.encoder(x))
                raw = (rec - x).norm(dim=1)
                via_top = (torch.cdist(rec, top, compute_mode=NO_MM) + torch.cdist(x, bot, compute_mode=NO_MM)).min(1).values
                via_bot = (torch.cdist(rec, bot, compute_mode=NO_MM) + torch.cdist(x, top, compute_mode=NO_MM)).min(1).values
                quotient = torch.minimum(raw, torch.minimum(via_top, via_bot))
                update(whole, "raw", raw, piece, t)
                update(whole, "quotient", quotient, piece, t)
                # One net step of margin, so that every point of the region is within the mesh of a net point that enters the maximum.
                if kind == "arc":
                    for t0 in args.t0:
                        mask = t >= t0 - spacing
                        update(arc_max, t0, raw[mask], piece, t[mask])
                else:
                    for s0 in args.s0:
                        mask = t <= s0 + spacing
                        update(cyl_max, s0, raw[mask], piece, t[mask])
                n_points += len(par)
        print(f"[{args.system}] impact {j} done, {n_points} points, {time.time() - t_start:.0f} s", flush=True)

    mesh = 0.5 * max_chord
    slack = L_f * mesh
    rows = []
    for t0 in args.t0:
        rows.append(dict(region=f"arcs, flow time >= {t0:g}", max_over_net=arc_max[t0][0], attained_at=arc_max[t0][1], bound=arc_max[t0][0] + slack))
    for s0 in args.s0:
        rows.append(dict(region=f"cylinders, s <= {s0:g}", max_over_net=cyl_max[s0][0], attained_at=cyl_max[s0][1], bound=cyl_max[s0][0] + slack))
    for t0, s0 in zip(args.t0, args.s0):
        m = max(arc_max[t0][0], cyl_max[s0][0])
        rows.append(dict(region=f"arcs, flow time >= {t0:g}, and cylinders, s <= {s0:g}", max_over_net=m, attained_at=None, bound=m + slack))
    out = dict(
        system=args.system,
        device=str(device),
        delta=args.delta,
        n_points=n_points,
        max_consecutive_chord=max_chord,
        mesh=mesh,
        L_E=L_E,
        L_D=L_D,
        L_f=L_f,
        L_f_times_mesh=slack,
        whole_net=dict(
            reconstruction_raw=dict(max_over_net=whole["raw"][0], attained_at=whole["raw"][1], bound=whole["raw"][0] + slack),
            reconstruction_quotient_aware=dict(max_over_net=whole["quotient"][0], attained_at=whole["quotient"][1], bound=whole["quotient"][0] + slack),
        ),
        regions=rows,
        seconds=time.time() - t_start,
    )
    target = args.out_dir / "review"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"reconstruction_by_parameter_region_{args.system}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1), flush=True)
    print(f"[{args.system}] wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
