#!/usr/bin/env python
"""Comparison of the reviewed outputs with the outputs stored by the first run, and the counts quoted in the note.

Reads <dir>/analysis (first run), <dir>/analysis_reviewed (rerun after the arc of directions at the seams of the learned trace was resampled), <dir>/signatures (first run), and <dir>/review/signatures_rerun (rerun of the Julia driver, including a run over FF{3} and a run with positions in the original unit).

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/compare_with_stored_outputs.py --out-dir <dir>

Output: <dir>/review/comparison_with_stored_outputs.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

RHO = 1.0 / math.pi


def compare_tables(path_a, path_b, keys):
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    out = dict(rows_first=len(a), rows_reviewed=len(b), same_keys=bool(len(a) == len(b) and (a[keys].values == b[keys].values).all()))
    if not out["same_keys"]:
        return out
    differing = {}
    for col in a.columns:
        if col in keys or col not in b.columns:
            continue
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            x, y = a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                with np.errstate(invalid="ignore"):
                    differing[col] = dict(rows=int((~same).sum()), largest_absolute_difference=float(np.nanmax(np.abs(x - y)[~same])))
        else:
            same = (a[col].astype(str) == b[col].astype(str))
            if not same.all():
                differing[col] = dict(rows=int((~same).sum()))
    out["columns_that_differ"] = differing
    return out


def compare_signatures(path_a, path_b):
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    m = a.merge(b, on=["case", "segment_id"], suffixes=("_a", "_b"))
    fa, fb = m.first_birth_a.to_numpy(dtype=float), m.first_birth_b.to_numpy(dtype=float)
    both = ~np.isnan(fa) & ~np.isnan(fb)
    return dict(
        rows_a=len(a), rows_b=len(b), rows_matched=len(m),
        rows_with_bar_a=int((m.n_bars_a > 0).sum()), rows_with_bar_b=int((m.n_bars_b > 0).sum()),
        bar_only_in_a=int(((m.n_bars_a > 0) & (m.n_bars_b == 0)).sum()), bar_only_in_b=int(((m.n_bars_a == 0) & (m.n_bars_b > 0)).sum()),
        n_bars_differ=int((m.n_bars_a != m.n_bars_b).sum()),
        largest_first_birth_difference=float(np.abs(fa - fb)[both].max()) if both.any() else 0.0,
        rows_with_first_birth_difference_above_1e_12=int((np.abs(fa - fb)[both] > 1e-12).sum()),
        errors_a=int(m.error_a.notna().sum()), errors_b=int(m.error_b.notna().sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    first, reviewed, rerun = os.path.join(out, "analysis"), os.path.join(out, "analysis_reviewed"), os.path.join(out, "review", "signatures_rerun")
    with open(os.path.join(out, "config.json")) as fh:
        C = json.load(fh)["C"]
    report = {}

    report["tables_first_run_against_reviewed"] = {
        "hausdorff.csv": compare_tables(os.path.join(first, "hausdorff.csv"), os.path.join(reviewed, "hausdorff.csv"), ["case", "segment_id"]),
        "hausdorff_secondary_C.csv": compare_tables(os.path.join(first, "hausdorff_secondary_C.csv"), os.path.join(reviewed, "hausdorff_secondary_C.csv"), ["case", "segment_id"]),
        "stable_window_tube.csv": compare_tables(os.path.join(first, "stable_window_tube.csv"), os.path.join(reviewed, "stable_window_tube.csv"), ["case", "segment_id"]),
        "stable_window_ideal.csv": compare_tables(os.path.join(first, "stable_window_ideal.csv"), os.path.join(reviewed, "stable_window_ideal.csv"), ["case", "segment_id"]),
    }
    report["learned_trace"] = {}
    for name, d in (("first_run", first), ("reviewed", reviewed)):
        with open(os.path.join(d, "learned_trace.json")) as fh:
            report["learned_trace"][name] = json.load(fh)

    sig = os.path.join(out, "signatures")
    report["signatures_first_run_against_rerun"] = {d: compare_signatures(os.path.join(sig, d, "signatures.csv"), os.path.join(rerun, d, "signatures.csv")) for d in ("tube_main", "tube_noise", "tube_raw", "ideal_main", "tube_unscaled_main")}
    report["positions_in_box_units_against_original_unit"] = compare_signatures(os.path.join(rerun, "tube_main", "signatures.csv"), os.path.join(rerun, "tube_unscaled_main", "signatures.csv"))
    f2 = pd.concat([pd.read_csv(os.path.join(sig, d, "signatures.csv")) for d in ("tube_main", "tube_noise", "tube_raw")])
    f2_path = os.path.join(out, "review", "signatures_tube_all_F2.csv")
    f2.to_csv(f2_path, index=False)
    report["FF2_against_FF3_tube"] = compare_signatures(f2_path, os.path.join(rerun, "tube_all_F3", "signatures.csv"))

    # Counts quoted in the note, from the reviewed tables.
    sw = pd.read_csv(os.path.join(reviewed, "stable_window_tube.csv"))
    v = sw[sw.corollary_applies]
    half_birth = 0.5 * v.package_first_birth
    tol = 1e-12
    counts = dict(
        rows=len(sw), corollary_applies=len(v),
        corollary_applies_by_fraction={str(k): int(n) for k, n in v.groupby("fraction").size().items()},
        rows_by_fraction={str(k): int(n) for k, n in sw.groupby("fraction").size().items()},
        cech=sw.agreement_cech.value_counts().to_dict(), package_radius_2r=sw.agreement_package_radius_2r.value_counts().to_dict(), package_radius_r=sw.agreement_package_radius_r.value_counts().to_dict(),
        package_radius_r_no_by_fraction={str(k): int(n) for k, n in v[v.agreement_package_radius_r == "no"].groupby("fraction").size().items()},
        largest_cech_onset_over_eps_upper=float((v.cech_onset_F2 / v.eps_upper).max()),
        largest_cech_onset_over_eps_lower=float((v.cech_onset_F2 / v.eps).max()),
        rows_with_cech_onset_above_eps_lower=int((v.cech_onset_F2 > v.eps).sum()),
        rows_with_cech_onset_above_eps_upper=int((v.cech_onset_F2 > v.eps_upper).sum()),
        comparison_tolerance=tol,
        half_birth_below_cech_onset=int((half_birth < v.cech_onset_F2 - tol).sum()),
        half_birth_equal_cech_onset_within_tolerance=int((np.abs(half_birth - v.cech_onset_F2) <= tol).sum()),
        half_birth_above_cech_onset=int((half_birth > v.cech_onset_F2 + tol).sum()),
        half_birth_below_cech_onset_without_tolerance=int((half_birth < v.cech_onset_F2).sum()),
        half_birth_above_cech_onset_without_tolerance=int((half_birth > v.cech_onset_F2).sum()),
        largest_excess_of_half_birth_over_cech_onset=float((half_birth - v.cech_onset_F2).max()),
        package_bars=sw.package_n_bars.value_counts().to_dict(), package_errors=int(sw.package_error.notna().sum()),
    )
    silent = sw[~sw.corollary_applies]
    rank_one_admissible = silent[np.isfinite(silent.cech_onset_F2) & (silent.cech_onset_F2 < silent.r0_P)]
    counts["corollary_silent_rows"] = len(silent)
    counts["corollary_silent_rows_with_cech_rank_one_at_an_admissible_radius"] = len(rank_one_admissible)
    counts["corollary_silent_rows_with_cech_rank_one_by_fraction"] = {str(k): int(n) for k, n in rank_one_admissible.groupby("fraction").size().items()}
    long = sw[(sw.fraction >= 1.25) & sw.arm.isin([0, 2, 3, 5, 6])]
    counts["segments_of_1p25_or_2_periods_arms_0_2_3_5_6"] = dict(rows=len(long), with_bar=int((long.package_n_bars > 0).sum()), largest_first_birth=float(long.package_first_birth.max()))
    raw = sw[sw.arm == 1]
    counts["raw"] = dict(
        rows=len(raw), eps_min=float(raw.eps.min()), eps_max=float(raw.eps.max()), eps_min_full_cycle=float(raw[raw.segment_id == "a1.00"].eps.min()), eps_max_full_cycle=float(raw[raw.segment_id == "a1.00"].eps.max()),
        rows_with_finite_winding_onset=int(np.isfinite(raw.cech_onset_F2).sum()), rows_with_package_bar=int((raw.package_n_bars > 0).sum()),
        rows_with_package_bar_differences_across=int(((raw.package_n_bars > 0) & raw.case.str.contains("across")).sum()),
        rows_with_package_bar_differences_within=int(((raw.package_n_bars > 0) & raw.case.str.contains("within")).sum()),
        rows_with_a_point_outside_Y=int((raw.package_points_outside_Y > 0).sum()), rows_with_r0_P_zero=int((raw.r0_P == 0).sum()),
        r0_P_min_differences_within=float(raw[raw.case.str.contains("within")].r0_P.min()), r0_P_max_differences_within=float(raw[raw.case.str.contains("within")].r0_P.max()),
    )
    report["counts_tube"] = counts
    si = pd.read_csv(os.path.join(reviewed, "stable_window_ideal.csv"))
    vi = si[si.corollary_applies]
    report["counts_ideal"] = dict(rows=len(si), corollary_applies=len(vi), cases=sorted(vi.case.unique().tolist()), cech=vi.agreement_cech.value_counts().to_dict(), package_radius_2r=vi.agreement_package_radius_2r.value_counts().to_dict(), package_radius_r=vi.agreement_package_radius_r.value_counts().to_dict())

    # Bounds against the measured errors, full-cycle segment.
    cases = pd.read_csv(os.path.join(out, "cases.csv"))
    h = pd.read_csv(os.path.join(reviewed, "hausdorff.csv"))
    full = h[h.segment_id == "a1.00"].merge(cases, on="case")
    lip = max(1.0, math.pi * C)
    bounds = {}
    a2, a6 = full[full.arm == 2], full[full.arm == 6]
    bounds["exact_directions_eps_at_most_lip_h_over_2"] = bool((a2.eps <= 0.5 * lip * a2.h).all())
    bounds["exact_directions_largest_gap_to_chord_formula"] = float(np.abs(a2.eps - 2.0 * RHO * np.sin(np.pi * a2.h / 4.0)).max())
    bounds["finite_differences_eps_upper_at_most_theorem_bound"] = bool((a6.eps_upper <= np.maximum(a6.h, 2.0 * C * math.pi * a6.h)).all())
    bounds["finite_differences_eps_over_h_min_max"] = [float((a6.eps / a6.h).min()), float((a6.eps / a6.h).max())]
    cyl = full[(full.arm == 3) & (full.variant == "cylinder mesh")]
    bounds["cylinder_eps_at_most_lip_ell_over_2m"] = bool((cyl.eps <= 0.5 * lip / cyl.m).all())
    bounds["cylinder_largest_gap_to_chord_formula"] = float(np.abs(cyl.eps - 2.0 * RHO * np.sin(np.pi / (4.0 * cyl.m))).max())
    tr = full[(full.arm == 3) & (full.variant == "translation")]
    tr_bound = lip * (tr.eta + 0.5 / tr.m)
    bounds["translated_bridge_eps_at_most_lip_eta_plus_ell_over_2m"] = bool((tr.eps <= tr_bound).all())
    # The upper value adds the discretization error of the dense sampling of A, so it can exceed a bound that the exact value meets with equality up to rounding.
    bounds["translated_bridge_upper_value_above_bound"] = [dict(eta=float(e), excess=float(x)) for e, x in zip(tr.eta, tr.eps_upper - tr_bound) if x > 0]
    bounds["discretization_error"] = float(full.discretization_error.max())
    noise_rows = []
    for _, r in full[full.arm == 4].iterrows():
        clean = a6[a6.N == r.N].iloc[0]
        chord = 2.0 * RHO * math.sin(math.pi * r.h / 2.0)
        bound = clean.eps_upper + max(r.sigma, 4.0 * C * r.sigma / chord)
        noise_rows.append(dict(case=r.case, h=float(r.h), sigma=float(r.sigma), eps=float(r.eps), eps_upper=float(r.eps_upper), noise_free_eps_upper=float(clean.eps_upper), direction_term=float(4.0 * C * r.sigma / chord), bound=float(bound), within_bound=bool(r.eps_upper <= bound)))
    bounds["noise"] = noise_rows
    bounds["noise_all_within_bound"] = all(r["within_bound"] for r in noise_rows)
    report["bounds"] = bounds

    # Learned clouds of the final checkpoint against the exact clouds at the same mesh (distance to A, full-cycle segment).
    eps = full.set_index("case").eps
    tags = [f"N{int(N):04d}" for N in sorted(a2.N)]
    report["learned_against_exact_clouds"] = dict(
        finite_differences=float(max(abs(eps[f"a5_fd_{t}"] - eps[f"a6_fd_{t}"]) for t in tags)),
        field_directions=float(max(abs(eps[f"a5_field_{t}"] - eps[f"a2_exact_{t}"]) for t in tags)),
        autodiff_directions=float(max(abs(eps[f"a5_autodiff_{t}"] - eps[f"a2_exact_{t}"]) for t in tags)),
    )

    # Directed distances of the independent recomputation against the stored ones, when present.
    recomputed_path = os.path.join(out, "review", "independent_recomputation.json")
    if os.path.exists(recomputed_path):
        with open(recomputed_path) as fh:
            recomputed = json.load(fh)
        stored_rows = h.set_index(["case", "segment_id"])
        d_pa, d_ap = [], []
        for row in recomputed["hausdorff_and_cech_onset"]:
            s = stored_rows.loc[(row["case"], row["segment_id"])]
            d_pa.append(row["d_P_to_A"] - s.d_cloud_to_trace)  # brute force over a dense sampling of A minus the closed form
            d_ap.append(row["d_A_to_P"] - s.d_trace_to_cloud)  # two dense samplings of A
        report["directed_distances_recomputed_minus_stored"] = dict(
            segments=len(d_pa), dense_points_recomputed=recomputed["n_dense"],
            discretization_error_recomputed=float(recomputed["hausdorff_and_cech_onset"][0]["delta"]), discretization_error_stored=float(h.discretization_error.max()),
            cloud_to_A_min=float(min(d_pa)), cloud_to_A_max=float(max(d_pa)), A_to_cloud_min=float(min(d_ap)), A_to_cloud_max=float(max(d_ap)),
        )

    # Rerun of the encoder training (same command and seed), when present.
    rerun_learned = os.path.join(out, "review", "learned_rerun")
    if os.path.exists(os.path.join(rerun_learned, "metrics.json")):
        import torch

        learned = {}
        for name in ("metrics.json", "metrics_adam01000.json"):
            with open(os.path.join(out, "learned", name)) as fh:
                a = json.load(fh)
            with open(os.path.join(rerun_learned, name)) as fh:
                b = json.load(fh)
            diffs = {k: float(np.max(np.abs(np.asarray(a[k], dtype=float) - np.asarray(b[k], dtype=float)))) for k in a if k != "train_seconds"}
            learned[name] = dict(largest_absolute_difference=max(diffs.values()), key_of_largest_difference=max(diffs, key=diffs.get), train_seconds_first_run=a.get("train_seconds"), train_seconds_rerun=b.get("train_seconds"))
        for name in ("model.pt", "model_adam01000.pt"):
            sa = torch.load(os.path.join(out, "learned", name), map_location="cpu", weights_only=False)["state_dict"]
            sb = torch.load(os.path.join(rerun_learned, name), map_location="cpu", weights_only=False)["state_dict"]
            learned[name] = dict(largest_absolute_weight_difference=max(float((sa[k] - sb[k]).abs().max()) for k in sa))
        report["encoder_training_first_run_against_rerun"] = learned

    def plain(obj):
        if isinstance(obj, dict):
            return {str(k): plain(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [plain(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return "inf" if math.isinf(obj) else float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    path = os.path.join(out, "review", "comparison_with_stored_outputs.json")
    with open(path, "w") as fh:
        json.dump(plain(report), fh, indent=2)
    print(json.dumps(plain(report), indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
