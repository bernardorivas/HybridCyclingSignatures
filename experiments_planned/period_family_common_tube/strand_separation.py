#!/usr/bin/env python3
"""Step C, part 1. Strand separation of the period-m lifts, directed distances to the period-1 lift, and the winding number around it.

Inputs are the corner-filled lifts of ``exact_suspension_lifts.py`` (npz files with positions, tangents, kind, piece).

Phase. Stride j of a period-m lift is arc j followed by its bridge and corner samples (``piece == j``). The phase of a sample is j plus the fraction of the d_C polygon length (C = 1) of stride j that precedes it, a number in [0, m).

Lag classes. For a pair (a, b) let D be the phase difference of b relative to a, taken modulo m. The pair has lag k (k = 0, ..., m - 1) if D is within a quarter stride of k modulo m. Lag 0 pairs are neighbors along the curve and are excluded. Lag k >= 1 pairs lie on distinct strands. Pairs in no lag class (more than a quarter stride from every integer) are points of the loop far from each other along the stride and are reported separately.

For m = 2^K the level of a lag is its 2-adic valuation: lag m/2 joins the finest sub-strands, odd lags join the coarsest ones.

The library function ``nonlocal_min_distance`` is evaluated with the window equal to a quarter of the mean stride length (d_C polygon length divided by 4 m), so that along-curve neighbors within a quarter stride are excluded and every other strand is admitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

import compass_model as cm  # noqa: F401  (sets sys.path)
import exact_suspension_lib as lib

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def load_lift(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("positions", "tangents", "kind", "piece", "t_phys")}


def consecutive(P, U, C):
    dp = np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)
    du = np.linalg.norm(U - np.roll(U, -1, axis=0), axis=1)
    return np.maximum(dp, C * du)


def phase_coordinate(lift: dict, m: int) -> np.ndarray:
    steps = consecutive(lift["positions"], lift["tangents"], 1.0)
    piece = lift["piece"]
    phase = np.zeros(len(piece))
    for j in range(m):
        idx = np.flatnonzero(piece == j)
        if not np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)):
            raise RuntimeError("stride samples are not contiguous")
        length = steps[idx].sum()
        phase[idx] = j + np.concatenate([[0.0], np.cumsum(steps[idx][:-1])]) / length
    return phase


def quantile_row(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {f"q{int(round(100 * q)):03d}": float(np.quantile(finite, q)) for q in QUANTILES}


def lag_distances(lift: dict, phase: np.ndarray, m: int, c_values, chunk: int = 1000):
    """Per-sample minimum distance to each lag class, for each C (C = 0 is position only)."""
    P, U = lift["positions"], lift["tangents"]
    n = len(P)
    out = {c: np.full((n, m + 1), np.inf) for c in c_values}  # column k: lag k; column m: pairs in no lag class
    arg = {c: np.full((n, m + 1), -1, dtype=np.int64) for c in c_values}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        dp = cdist(P[start:stop], P)
        du = cdist(U[start:stop], U)
        diff = (phase[None, :] - phase[start:stop, None]) % m
        nearest = np.rint(diff)
        klass = (nearest.astype(np.int16) % m).astype(np.int16)
        klass[np.abs(diff - nearest) > 0.25] = m
        rows = np.arange(stop - start)
        for c in c_values:
            d = dp if c == 0 else np.maximum(dp, c * du)
            for k in range(1, m + 1):
                masked = np.where(klass == k, d, np.inf)
                best = np.argmin(masked, axis=1)
                out[c][start:stop, k] = masked[rows, best]
                arg[c][start:stop, k] = best
    return out, arg


def lag_distances_banded(lift: dict, phase: np.ndarray, m: int, c_values, band: float, chunk: int = 500, lags=None):
    """Per-sample minimum distance to each lag class k >= 1, with the lag class narrowed to phase differences within ``band`` of k.

    Only candidates in the phase window are compared, which makes lifts with many samples tractable. The column m (pairs in no lag class) is left at infinity.
    """
    P, U = lift["positions"], lift["tangents"]
    n = len(P)
    out = {c: np.full((n, m + 1), np.inf) for c in c_values}
    arg = {c: np.full((n, m + 1), -1, dtype=np.int64) for c in c_values}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        rows = np.arange(stop - start)
        for k in (range(1, m) if lags is None else lags):
            lo = (phase[start] + k - band) % m
            hi = (phase[stop - 1] + k + band) % m
            a = int(np.searchsorted(phase, lo, side="left"))
            b = int(np.searchsorted(phase, hi, side="right"))
            cand = np.arange(a, b) if a < b else np.concatenate([np.arange(a, n), np.arange(0, b)])
            dp = cdist(P[start:stop], P[cand])
            du = cdist(U[start:stop], U[cand])
            offset = (phase[cand][None, :] - phase[start:stop, None] - k + m / 2.0) % m - m / 2.0
            outside = np.abs(offset) > band
            for c in c_values:
                d = dp.copy() if c == 0 else np.maximum(dp, c * du)
                d[outside] = np.inf
                best = np.argmin(d, axis=1)
                out[c][start:stop, k] = d[rows, best]
                arg[c][start:stop, k] = cand[best]
    return out, arg


def directed(P_a, U_a, P_b, U_b, c_values, chunk: int = 1000):
    """For each sample of a: distance to the nearest sample of b and its index, for each C."""
    n = len(P_a)
    dist = {c: np.empty(n) for c in c_values}
    idx = {c: np.empty(n, dtype=np.int64) for c in c_values}
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        dp = cdist(P_a[start:stop], P_b)
        du = cdist(U_a[start:stop], U_b)
        rows = np.arange(stop - start)
        for c in c_values:
            d = dp if c == 0 else np.maximum(dp, c * du)
            best = np.argmin(d, axis=1)
            dist[c][start:stop] = d[rows, best]
            idx[c][start:stop] = best
    return dist, idx


def winding_number(nearest: np.ndarray, gamma_fraction: np.ndarray):
    """Sum of the wrapped increments of the period-1 phase along the closed daughter loop."""
    theta = gamma_fraction[nearest]
    increments = np.roll(theta, -1) - theta
    increments = (increments + 0.5) % 1.0 - 0.5
    return float(increments.sum()), float(np.max(np.abs(increments)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lift-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--regimes", default="period1,period2,period4")
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--band", type=float, default=None, help="narrow each lag class to phase differences within this value and search only that window (for lifts with many samples)")
    parser.add_argument("--skip-library", action="store_true", help="skip exact_suspension_lib.nonlocal_min_distance (brute force over all pairs)")
    args = parser.parse_args()

    summary = json.loads((args.lift_dir / "lift_summary.json").read_text())
    c_values = (1.0, 0.2, 0.0)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for label in [item.strip() for item in args.regimes.split(",") if item.strip()]:
        out_json = args.out_dir / f"strand_separation_{label}.json"
        out_npz = args.out_dir / f"strand_separation_{label}.npz"
        for path in (out_json, out_npz):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        rows = [r for r in summary if r["regime"] == label and r["variant"] == "corner_filled"]
        gamma_row = next(r for r in rows if r["orbit"] == "period1")
        gamma = load_lift(args.lift_dir / f"{gamma_row['base']}.npz")
        result: dict = {"regime": label, "period1_lift": gamma_row["base"], "n_period1": int(len(gamma["positions"]))}
        arrays: dict = {}

        # Period-1 loop: self-distance beyond a quarter of the loop, by the library function.
        result["lag_class_half_width"] = 0.25 if args.band is None else args.band
        for c in (1.0, 0.2):
            steps = consecutive(gamma["positions"], gamma["tangents"], c)
            window = steps.sum() / 4.0
            result[f"period1_length_dC_C{c}"] = float(steps.sum())
            result[f"period1_h_C{c}"] = float(steps.max())
            if not args.skip_library:
                values = lib.nonlocal_min_distance(gamma["positions"], gamma["tangents"], c, window, closed=True, chunk=args.chunk)
                result[f"period1_nonlocal_min_quarter_loop_C{c}"] = quantile_row(values)

        daughter_rows = [r for r in rows if r["orbit"] != "period1"]
        if daughter_rows:
            row = daughter_rows[0]
            m = int(row["orbit"].replace("period", ""))
            lift = load_lift(args.lift_dir / f"{row['base']}.npz")
            n = len(lift["positions"])
            phase = phase_coordinate(lift, m)
            result.update({"daughter_lift": row["base"], "m": m, "n_daughter": int(n)})
            arrays["phase"] = phase
            arrays["kind"] = lift["kind"]

            if args.band is None:
                lag, lag_arg = lag_distances(lift, phase, m, c_values, args.chunk)
            else:
                lag, lag_arg = lag_distances_banded(lift, phase, m, c_values, args.band, min(args.chunk, 500))
            for c in c_values:
                tag = f"C{c}"
                arrays[f"lag_distance_{tag}"] = lag[c]
                per_lag = {}
                for k in range(1, m):
                    column = lag[c][:, k]
                    i_min = int(np.argmin(column))
                    partner_offset = (phase[lag_arg[c][:, k]] - phase - k + m / 2.0) % m - m / 2.0
                    per_lag[str(k)] = {
                        **quantile_row(column),
                        "max_abs_partner_phase_offset": float(np.max(np.abs(partner_offset))),
                        "argmin_partner_phase_offset": float(partner_offset[i_min]),
                        "argmin_sample": i_min,
                        "argmin_partner": int(lag_arg[c][i_min, k]),
                        "argmin_phase": float(phase[i_min]),
                        "argmin_kind": lib.KIND_NAMES[int(lift["kind"][i_min])],
                        "argmin_t_phys": float(lift["t_phys"][i_min]),
                    }
                levels = {}
                valuation = lambda k: (k & -k).bit_length() - 1  # noqa: E731
                for level in sorted({valuation(k) for k in range(1, m)}):
                    lags = [k for k in range(1, m) if valuation(k) == level]
                    column = np.min(lag[c][:, lags], axis=1)
                    levels[str(level)] = {"lags": lags, **quantile_row(column)}
                odd = [k for k in range(1, m) if k % 2 == 1]
                all_lags = np.min(lag[c][:, 1:m], axis=1)
                result[f"lag_{tag}"] = per_lag
                result[f"level_{tag}"] = levels
                result[f"min_strand_separation_{tag}"] = float(all_lags.min())
                result[f"min_odd_lag_separation_{tag}"] = float(np.min(lag[c][:, odd]))
                result[f"all_lag_distribution_{tag}"] = quantile_row(all_lags)
                if args.band is None:
                    result[f"same_loop_far_pairs_{tag}"] = quantile_row(lag[c][:, m])

            for c in (1.0, 0.2):
                steps = consecutive(lift["positions"], lift["tangents"], c)
                window = steps.sum() / (4.0 * m)
                result[f"daughter_length_dC_C{c}"] = float(steps.sum())
                result[f"daughter_h_C{c}"] = float(steps.max())
                if not args.skip_library:
                    values = lib.nonlocal_min_distance(lift["positions"], lift["tangents"], c, window, closed=True, chunk=args.chunk)
                    arrays[f"nonlocal_min_C{c}"] = values
                    result[f"nonlocal_window_C{c}"] = float(window)
                    result[f"nonlocal_min_library_C{c}"] = quantile_row(values)

            # Directed distances and winding number around the period-1 lift.
            d_ag, i_ag = directed(lift["positions"], lift["tangents"], gamma["positions"], gamma["tangents"], c_values, args.chunk)
            d_ga, _ = directed(gamma["positions"], gamma["tangents"], lift["positions"], lift["tangents"], c_values, args.chunk)
            gamma_steps = consecutive(gamma["positions"], gamma["tangents"], 1.0)
            gamma_fraction = np.concatenate([[0.0], np.cumsum(gamma_steps[:-1])]) / gamma_steps.sum()
            for c in c_values:
                tag = f"C{c}"
                arrays[f"dist_daughter_to_period1_{tag}"] = d_ag[c]
                arrays[f"dist_period1_to_daughter_{tag}"] = d_ga[c]
                winding, max_step = winding_number(i_ag[c], gamma_fraction)
                result[f"sup_daughter_to_period1_{tag}"] = float(d_ag[c].max())
                result[f"sup_period1_to_daughter_{tag}"] = float(d_ga[c].max())
                result[f"daughter_to_period1_distribution_{tag}"] = quantile_row(d_ag[c])
                result[f"period1_to_daughter_distribution_{tag}"] = quantile_row(d_ga[c])
                result[f"winding_number_{tag}"] = winding
                result[f"winding_max_phase_step_{tag}"] = max_step
            print(
                f"{label}: m = {m}, N = {n}, min strand separation (C=1) = {result['min_strand_separation_C1.0']:.6f}, "
                f"min odd-lag separation = {result['min_odd_lag_separation_C1.0']:.6f}, "
                f"sup d(a, Gamma_1) = {result['sup_daughter_to_period1_C1.0']:.6f}, sup d(y, A) = {result['sup_period1_to_daughter_C1.0']:.6f}, "
                f"winding = {result['winding_number_C1.0']:.6f}",
                flush=True,
            )
        else:
            print(f"{label}: period-1 regime, N = {result['n_period1']}", flush=True)
        with open(out_json, "x") as handle:
            json.dump(result, handle, indent=1)
        with open(out_npz, "xb") as handle:
            np.savez_compressed(handle, **arrays)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
