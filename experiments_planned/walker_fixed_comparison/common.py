"""Shared functions of the walker fixed-comparison experiment (rules in PROTOCOL.md of the output folder)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE_ROOT = PLANNED.parent
OUT_ROOT = PLANNED / "outputs" / "walker_fixed_comparison_2026-11-18"
C_METRIC = 0.3
RUNS = ("rimless_diff", "rimless_vfield", "compass_vfield", "compass_diff")


def dC_matrix(P1, U1, P2, U2, C=C_METRIC, chunk=512):
    """d_C between the rows of (P1, U1) and (P2, U2): max(|p - q|, C |u - w|)."""
    out = np.empty((len(P1), len(P2)))
    for a in range(0, len(P1), chunk):
        p = P1[a:a + chunk, None, :] - P2[None, :, :]
        u = U1[a:a + chunk, None, :] - U2[None, :, :]
        out[a:a + chunk] = np.maximum(np.sqrt((p * p).sum(-1)), C * np.sqrt((u * u).sum(-1)))
    return out


def covering_arc(phases: np.ndarray) -> float:
    """Length of the shortest closed arc of R/Z containing the phases (1 - largest circular gap)."""
    if len(phases) <= 1:
        return 0.0
    s = np.sort(np.mod(phases, 1.0))
    gaps = np.diff(np.concatenate([s, [s[0] + 1.0]]))
    return float(1.0 - gaps.max())


def dstar(dist_row: np.ndarray, phase: np.ndarray) -> float:
    """Distance of the first reference point, in order of distance, whose inclusion makes the covering arc of
    the phases reach 1/2. The phases of {q : d(q, x) < rho} lie in an open half circle iff rho <= dstar.
    Returns inf if the arc never reaches 1/2."""
    order = np.argsort(dist_row, kind="stable")
    ph = phase[order]
    if covering_arc(ph) < 0.5:
        return float("inf")
    lo, hi = 1, len(order)  # smallest k with covering_arc(ph[:k]) >= 1/2 lies in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        if covering_arc(ph[:mid]) >= 0.5:
            hi = mid
        else:
            lo = mid + 1
    return float(dist_row[order[lo - 1]])


def phase_function(dist_to_ref: np.ndarray, phase: np.ndarray, R: float):
    """f = arg(sum_q max(0, R - d) exp(2 pi i phase_q)) / (2 pi) in [0, 1) for each row; nan where no weight."""
    w = np.maximum(0.0, R - dist_to_ref)
    z = w @ np.exp(2j * np.pi * phase)
    f = np.mod(np.angle(z) / (2 * np.pi), 1.0)
    f[w.sum(axis=1) <= 0] = np.nan
    return f, np.abs(z) / np.maximum(w.sum(axis=1), 1e-300)


def principal(delta):
    """Principal value in (-1/2, 1/2]."""
    t = delta - np.round(delta)
    return np.where(t == -0.5, 0.5, t)


def load_reference(run: str) -> dict:
    z = np.load(OUT_ROOT / run / "reference" / "reference.npz")
    return {k: z[k] for k in z.files}
