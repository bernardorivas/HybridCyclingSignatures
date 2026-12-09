#!/usr/bin/env python
"""Write the clouds of the six arms, the segment list, and the point sets that define the comparison spaces.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/generate_clouds.py --out-dir <dir> [--learned-dir <dir>/learned]

Outputs under <dir>: config.json, cases.csv, segments.csv, clouds/<case>_{positions,tangents}.csv, comparison_space/{tube,ideal}_{positions,tangents}.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

import integrate_fire as ifb

C = 1.0 / math.pi  # tangent weight of d_C (provisional default: equal to the circle radius)
BOXSIZE = 0.04
SB_RADIUS = 1
TUBE_RADIUS = 0.12
N_PERIODS = 3
N_LIST = [8, 16, 32, 64, 128, 256, 512]
EVENT_H = 1.0 / 128.0
EVENT_M = 128
ETA_LIST = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
M_LIST = [1, 2, 4, 8, 16, 32, 64, 128]
NOISE_N = [64, 256]
SIGMA_LIST = [0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032]
SEGMENT_FRACTIONS = [0.5, 0.75, 1.0, 1.25, 2.0]
SEGMENT_START_FRACTIONS = {"a": 0.0, "b": 0.3}


def tube_representatives(radius, boxsize, sb_radius, n_theta=3000):
    """One sample point per box of the cubical cover of {(x, u) : |u| = 1, d_C((x, u), A) <= radius}."""
    theta = 2.0 * np.pi * np.arange(n_theta) / n_theta
    e = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    offsets = [np.zeros(2)]
    for rad in np.linspace(0.0, radius, 7)[1:]:
        for a in 2.0 * np.pi * np.arange(24) / 24:
            offsets.append(rad * np.array([math.cos(a), math.sin(a)]))
    psi_max = 2.0 * math.asin(min(1.0, radius / (2.0 * C)))
    found = {}
    for psi in np.linspace(-psi_max, psi_max, 15):
        u = np.stack([-np.sin(theta + psi), np.cos(theta + psi)], axis=1)
        for off in offsets:
            P = np.hstack([ifb.RHO * e + off, u])
            boxes, first = np.unique(ifb.quantize(P, boxsize, sb_radius), axis=0, return_index=True)
            for box, i in zip(map(tuple, boxes), first):
                found.setdefault(box, P[i])
    keys = sorted(found)
    return np.array([found[k] for k in keys])


def ideal_representatives(boxsize, sb_radius, n=20000):
    P = ifb.ideal_trace(n)
    _, first = np.unique(ifb.quantize(P, boxsize, sb_radius), axis=0, return_index=True)
    return P[np.sort(first)]


def learned_clouds(learned_dir, checkpoint, prefix):
    import torch  # noqa: F401
    import learned_representation as lr

    model, _ = lr.load_model(os.path.join(learned_dir, checkpoint))
    metrics_name = "metrics.json" if checkpoint == "model.pt" else checkpoint.replace("model_", "metrics_").replace(".pt", ".json")
    with open(os.path.join(learned_dir, metrics_name)) as fh:
        metrics = json.load(fh)
    Q, b = np.array(metrics["alignment_Q"]), np.array(metrics["alignment_b"])
    out = []
    for N in N_LIST:
        t = np.arange(N * N_PERIODS) * ifb.PERIOD / N
        z, v, f = lr.sample_trajectory(model, t)
        Z = z @ Q.T + b
        variants = {
            "fd": ifb.finite_difference_directions(Z),
            "field": lr.unit(f) @ Q.T,
            "autodiff": lr.unit(v) @ Q.T,
        }
        for name, U in variants.items():
            out.append((f"{prefix}_{name}_N{N:04d}", dict(arm=5, variant=checkpoint, directions=name, N=N, h=2.0 / N), np.hstack([Z, U]), N))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--learned-dir", default="")
    ap.add_argument("--learned-checkpoints", default="model.pt:a5")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    os.makedirs(os.path.join(out, "clouds"), exist_ok=True)
    os.makedirs(os.path.join(out, "comparison_space"), exist_ok=True)

    cases = []  # (name, meta, cloud, n_per_period)
    cloud, n_per = ifb.suspended_samples(2048, N_PERIODS)
    cases.append(("a0_ideal_N2048", dict(arm=0, variant="dense ideal sampling", directions="exact", N=2048, h=2.0 / 2048), cloud, n_per))
    for N in N_LIST:
        h = 2.0 / N
        for across in (True, False):
            cloud, n_per = ifb.raw_samples(N, N_PERIODS, across)
            name = "across" if across else "within"  # across the reset, or within arcs only
            cases.append((f"a1_raw_{name}_N{N:04d}", dict(arm=1, variant=f"differences {name}", directions="fd", N=N, h=h), cloud, n_per))
        cloud, n_per = ifb.suspended_samples(N, N_PERIODS, exact_directions=True)
        cases.append((f"a2_exact_N{N:04d}", dict(arm=2, variant="suspended", directions="exact", N=N, h=h), cloud, n_per))
        cloud, n_per = ifb.suspended_samples(N, N_PERIODS, exact_directions=False)
        cases.append((f"a6_fd_N{N:04d}", dict(arm=6, variant="suspended", directions="fd", N=N, h=h), cloud, n_per))
    for bridge in ("retraction", "rotation", "translation"):
        for eta in ETA_LIST:
            cloud, n_per = ifb.event_localized_samples(EVENT_H, eta, EVENT_M, bridge, N_PERIODS)
            tag = f"{eta:.3f}".replace(".", "p")
            cases.append((f"a3_{bridge}_eta{tag}", dict(arm=3, variant=bridge, directions="exact", h=EVENT_H, m=EVENT_M, eta=eta), cloud, n_per))
    for m in M_LIST:
        cloud, n_per = ifb.event_localized_samples(EVENT_H, 0.0, m, "retraction", N_PERIODS)
        cases.append((f"a3_cylinder_m{m:04d}", dict(arm=3, variant="cylinder mesh", directions="exact", h=EVENT_H, m=m, eta=0.0), cloud, n_per))
    for N in NOISE_N:
        for sigma in SIGMA_LIST:
            cloud, n_per = ifb.noisy_samples(N, N_PERIODS, sigma, seed=0)
            tag = f"{sigma:.4f}".replace(".", "p")
            cases.append((f"a4_noise_N{N:04d}_sigma{tag}", dict(arm=4, variant="noise", directions="fd", N=N, h=2.0 / N, sigma=sigma, seed=0), cloud, n_per))
    if args.learned_dir:
        for item in args.learned_checkpoints.split(","):
            checkpoint, prefix = item.split(":")
            cases.extend(learned_clouds(args.learned_dir, checkpoint, prefix))

    columns = ["arm", "variant", "directions", "N", "h", "m", "eta", "sigma", "seed"]
    with open(os.path.join(out, "cases.csv"), "w") as fc, open(os.path.join(out, "segments.csv"), "w") as fs:
        fc.write("case," + ",".join(columns) + ",n_samples,n_per_period\n")
        fs.write("case,segment_id,start,length,fraction,start_label\n")
        for name, meta, cloud, n_per in cases:
            assert np.allclose(np.linalg.norm(cloud[:, 2:], axis=1), 1.0)
            ifb.write_lift(os.path.join(out, "clouds"), name, cloud)
            fc.write(name + "," + ",".join(str(meta.get(c, "")) for c in columns) + f",{len(cloud)},{n_per}\n")
            for label, start_fraction in SEGMENT_START_FRACTIONS.items():
                start = 1 + int(math.floor(start_fraction * n_per))
                for fraction in SEGMENT_FRACTIONS:
                    length = max(2, int(round(fraction * n_per)))
                    assert start + length - 1 <= len(cloud)
                    fs.write(f"{name},{label}{fraction:.2f},{start},{length},{fraction},{label}\n")

    tube = tube_representatives(TUBE_RADIUS, BOXSIZE, SB_RADIUS)
    ifb.write_lift(os.path.join(out, "comparison_space"), "tube", tube)
    ideal = ideal_representatives(BOXSIZE, SB_RADIUS)
    ifb.write_lift(os.path.join(out, "comparison_space"), "ideal", ideal)

    config = dict(C=C, rho=ifb.RHO, boxsize=BOXSIZE, sb_radius=SB_RADIUS, tube_radius=TUBE_RADIUS, n_periods=N_PERIODS, N_list=N_LIST, event_h=EVENT_H, event_m=EVENT_M, eta_list=ETA_LIST, m_list=M_LIST, noise_N=NOISE_N, sigma_list=SIGMA_LIST, segment_fractions=SEGMENT_FRACTIONS, segment_start_fractions=SEGMENT_START_FRACTIONS, n_cases=len(cases), n_tube_boxes=len(tube), n_ideal_boxes=len(ideal))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    print(f"wrote {len(cases)} cases, {len(tube)} tube boxes, {len(ideal)} ideal boxes to {out}")


if __name__ == "__main__":
    main()
