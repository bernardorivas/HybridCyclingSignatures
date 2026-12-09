#!/usr/bin/env python
"""Train the encoder of the relaxed integrate-and-fire space (arm 5).

Loss = w_dyn mean |dE/dt - Omega (E - c)|^2 + w_speed mean (|dE/dt| - 1)^2 + w_glue |E(1, 1) - E(0, 0)|^2, where dE/dt is the autodiff derivative of E along the relaxed flow (d/dx on the flow interval, d/ds on the cylinder). The three terms vanish exactly for a circle of circumference 2 traversed at unit speed, in any position and orientation.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/train_encoder.py --out-dir <dir>
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch

import integrate_fire as ifb
import learned_representation as lr


def loss_terms(model, x, s):
    w_flow = torch.stack([x, torch.zeros_like(x)], dim=-1)
    w_cyl = torch.stack([torch.ones_like(s), s], dim=-1)
    w = torch.cat([w_flow, w_cyl])
    dw = torch.cat([
        torch.tensor([1.0, 0.0], dtype=torch.float64).expand_as(w_flow),
        torch.tensor([0.0, 1.0], dtype=torch.float64).expand_as(w_cyl),
    ])
    z, v = lr.encode_with_velocity(model, w, dw)
    dyn = ((v - model.field(z)) ** 2).sum(dim=-1).mean()
    speed = ((v.norm(dim=-1) - 1.0) ** 2).mean()
    ends = model.encoder(torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float64))
    glue = ((ends[0] - ends[1]) ** 2).sum()
    return dyn, speed, glue


def evaluate(model, n=4001):
    """Seam, speed, and field diagnostics, the rigid alignment to the exact circle, and the aligned deviation."""
    zf, vf = lr.flow_piece(model, n)
    zc, vc = lr.cylinder_piece(model, n)
    t = np.concatenate([np.linspace(0.0, 1.0, n), 1.0 + np.linspace(0.0, 1.0, n)])
    Z, V = np.vstack([zf, zc]), np.vstack([vf, vc])
    Q, b = lr.fit_rigid_alignment(Z, ifb.position(t))
    Za = Z @ Q.T + b
    with torch.no_grad():
        F = model.field(torch.as_tensor(Z)).numpy()
    speed = np.linalg.norm(V, axis=1)
    cosang = np.clip((lr.unit(V) * lr.unit(F)).sum(axis=1), -1.0, 1.0)
    cos_exact = np.clip((lr.unit(V) @ Q.T * ifb.direction(t)).sum(axis=1), -1.0, 1.0)
    u_fm, u_cp = lr.unit(vf[-1]), lr.unit(vc[0])
    u_cm, u_fp = lr.unit(vc[-1]), lr.unit(vf[0])
    return {
        "seam_gap": float(np.linalg.norm(zc[-1] - zf[0])),
        "seam_angle_flow_to_cylinder": float(math.acos(np.clip(u_fm @ u_cp, -1.0, 1.0))),
        "seam_angle_cylinder_to_flow": float(math.acos(np.clip(u_cm @ u_fp, -1.0, 1.0))),
        "speed_min": float(speed.min()),
        "speed_max": float(speed.max()),
        "field_residual_max": float(np.linalg.norm(V - F, axis=1).max()),
        "field_direction_angle_max": float(np.arccos(cosang).max()),
        "aligned_position_deviation_max": float(np.linalg.norm(Za - ifb.position(t), axis=1).max()),
        "aligned_direction_angle_max": float(np.arccos(cos_exact).max()),
        "alignment_Q": Q.tolist(),
        "alignment_b": b.tolist(),
        "alignment_det": float(np.linalg.det(Q)),
        "omega": model.omega.detach().numpy().tolist(),
        "center": model.center.detach().numpy().tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--adam-steps", type=int, default=6000)
    ap.add_argument("--lbfgs-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--w-dyn", type=float, default=1.0)
    ap.add_argument("--w-speed", type=float, default=1.0)
    ap.add_argument("--w-glue", type=float, default=10.0)
    ap.add_argument("--snapshot-steps", type=str, default="300,1000")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = vars(args).copy()
    model = lr.LatentModel(args.width, args.depth).double()
    weights = (args.w_dyn, args.w_speed, args.w_glue)
    snapshots = {int(v) for v in args.snapshot_steps.split(",") if v}

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adam_steps, eta_min=1e-5)
    log_rows = []
    t0 = time.time()
    for step in range(1, args.adam_steps + 1):
        x, s = torch.rand(args.batch), torch.rand(args.batch)
        terms = loss_terms(model, x, s)
        loss = sum(w * term for w, term in zip(weights, terms))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            row = [step, "adam", float(loss)] + [float(term) for term in terms]
            log_rows.append(row)
            print("step %5d adam loss %.3e dyn %.3e speed %.3e glue %.3e" % tuple(row[:1] + row[2:]), flush=True)
        if step in snapshots:
            lr.save_model(model, os.path.join(args.out_dir, f"model_adam{step:05d}.pt"), config)
            lr.write_json(os.path.join(args.out_dir, f"metrics_adam{step:05d}.json"), evaluate(model))

    if args.lbfgs_steps > 0:
        x = torch.linspace(0.0, 1.0, 513)
        s = torch.linspace(0.0, 1.0, 513)
        opt2 = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe")
        for step in range(1, args.lbfgs_steps + 1):
            def closure():
                opt2.zero_grad()
                terms = loss_terms(model, x, s)
                loss = sum(w * term for w, term in zip(weights, terms))
                loss.backward()
                return loss
            opt2.step(closure)
            if step % 20 == 0 or step == 1:
                terms = loss_terms(model, x, s)
                loss = sum(w * term for w, term in zip(weights, terms))
                row = [args.adam_steps + step, "lbfgs", float(loss)] + [float(term) for term in terms]
                log_rows.append(row)
                print("step %5d lbfgs loss %.3e dyn %.3e speed %.3e glue %.3e" % tuple(row[:1] + row[2:]), flush=True)

    lr.save_model(model, os.path.join(args.out_dir, "model.pt"), config)
    metrics = evaluate(model)
    metrics["train_seconds"] = time.time() - t0
    lr.write_json(os.path.join(args.out_dir, "metrics.json"), metrics)
    lr.write_json(os.path.join(args.out_dir, "config.json"), config)
    with open(os.path.join(args.out_dir, "training_log.csv"), "w") as fh:
        fh.write("step,optimizer,loss,dyn,speed,glue\n")
        for row in log_rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    for key in ("seam_gap", "seam_angle_flow_to_cylinder", "seam_angle_cylinder_to_flow", "speed_min", "speed_max", "field_residual_max", "aligned_position_deviation_max", "aligned_direction_angle_max", "alignment_det", "train_seconds"):
        print(f"{key} = {metrics[key]:.6g}")


if __name__ == "__main__":
    main()
