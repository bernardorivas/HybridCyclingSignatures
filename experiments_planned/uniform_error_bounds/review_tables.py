"""Markdown tables of the review: recomputed values next to the values of summary.json, the reconstruction error by parameter region, and the radii of the stored signature runs next to the distances computed here.

Reads the JSON files written by uniform_error_bounds.py, review_recomputation.py, reconstruction_by_parameter_region.py and review_stored_report.py, and the metadata files of the stored signature runs. Writes review/review_tables.md.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/review_tables.py --out-dir <abs path of the output directory>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
METADATA = {
    "rimless": CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / "rimless_wheel" / "subsegments_chyll_v2_phaseB_diff_metadata.txt",
    "compass": CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / "compass_gait_phi007" / "subsegments_chyll_v2_compass_phaseA_metadata.txt",
}


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, (str, bool, int)):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def agreement(a, b):
    """Number of leading significant digits on which a and b agree, from the relative difference."""
    if isinstance(a, str) or isinstance(b, str):
        return ""
    if a == b:
        return "identical"
    return str(max(0, min(15, int(math.floor(-math.log10(abs(a - b) / abs(a)))))))


def span(values):
    return f"{fmt(min(values))} to {fmt(max(values))}"


def section(name, out_dir):
    s = json.loads((out_dir / name / "summary.json").read_text())
    r = json.loads((out_dir / "review" / f"recomputation_{name}.json").read_text())
    p = json.loads((out_dir / "review" / f"reconstruction_by_parameter_region_{name}.json").read_text())
    rep = json.loads((out_dir / "review" / "stored_report_recomputation.json").read_text())[name]
    tc = json.loads((out_dir / "stored_tangent_chords.json").read_text())[name]
    diam = json.loads((out_dir / name / "k1_diameter.json").read_text())
    meta = dict(line.split("=", 1) for line in METADATA[name].read_text().splitlines() if "=" in line)
    k1, lip, net = s["k1"], s["lipschitz"], r["net"]
    cons = s["stored_lift_consecutive_dC"]["diff"]
    distortion = {row["rho_0"]: row for row in s["lower_distortion"] if row["metric"] == "one_identification"}
    jac = s["jacobian_spectral_norms_on_coarse_net_of_k1"]
    out = [f"## {name}", ""]

    checks = [c for n in r["lipschitz"]["networks"].values() for c in n["bounds_checked_in_400_bit_arithmetic"]]
    out.append(f"Supremum of the GELU derivative to 20 digits: {r['lipschitz']['gelu_derivative_supremum_20_digits']}; numerical maximum {r['lipschitz']['gelu_derivative_numerical_maximum']:.12f} at x = {r['lipschitz']['attained_at']:.8f}. Layer bounds sigma (1 + 1e-9) confirmed by a Cholesky factorization of sigma^2 I minus the exact Gram matrix in 400-bit arithmetic: {sum(checks)} of {len(checks)}.")
    out.append("")

    rows = [
        ["L_E", lip["L_E"], r["lipschitz"]["L_E"], ""],
        ["L_V", lip["L_V"], r["lipschitz"]["L_V"], ""],
        ["L_D", lip["L_D"], r["lipschitz"]["L_D"], ""],
        ["exp(L_V tau)", lip["flow_lipschitz_bound_exp_L_V_tau"], r["lipschitz"]["exp_L_V_tau"], ""],
        ["(i) reconstruction, max over net", k1["maxima"]["reconstruction_raw"]["value"], p["whole_net"]["reconstruction_raw"]["max_over_net"], f"net of {p['n_points']} points, mesh {fmt(p['mesh'])}"],
        ["(i) reconstruction, bound", k1["maxima"]["reconstruction_raw"]["value"] + (1.0 + lip["L_D"] * lip["L_E"]) * s["arguments"]["delta"], p["whole_net"]["reconstruction_raw"]["bound"], "same net"],
        ["(i) quotient-aware, max over net", k1["maxima"]["reconstruction_quotient_aware"]["value"], p["whole_net"]["reconstruction_quotient_aware"]["max_over_net"], "same net"],
        ["(i) quotient-aware, bound", k1["maxima"]["reconstruction_quotient_aware"]["value"] + (1.0 + lip["L_D"] * lip["L_E"]) * s["arguments"]["delta"], p["whole_net"]["reconstruction_quotient_aware"]["bound"], "same net"],
        ["(i) at seam distance >= 0.3, max over net", k1["reconstruction_raw_away_from_seams"]["0.3"]["value"], net["maxima"]["reconstruction_at_seam_distance_0.3"]["value"], f"net of {net['n_points']} points, mesh {fmt(net['mesh_from_chords'])}"],
        ["(i) at seam distance >= 0.5, max over net", k1["reconstruction_raw_away_from_seams"]["0.5"]["value"], net["maxima"]["reconstruction_at_seam_distance_0.5"]["value"], "same net"],
        ["(v) distance from E(K1) to the stored positions, max over net", k1["maxima"]["position_distance_to_stored_lift"]["value"], net["maxima"]["position_distance_to_stored_positions"]["value"], "same net, exact nearest sample"],
        ["(ii) seam gap, smallest", min(x["seam_gap"] for x in s["seams"]), min(x["seam_gap"] for x in r["seams"]), ""],
        ["(ii) seam gap, largest", max(x["seam_gap"] for x in s["seams"]), max(x["seam_gap"] for x in r["seams"]), ""],
        ["(iv) entry chord, largest", max(x["entry_chord"] for x in s["seams"]), max(x["entry_chord"] for x in r["seams"]), "autograd Jacobian-vector products"],
        ["(iv) entry angle (deg), largest", max(x["entry_angle_deg"] for x in s["seams"]), max(x["entry_angle_deg"] for x in r["seams"]), ""],
        ["(iv) exit chord, largest", max(x["exit_chord"] for x in s["seams"]), max(x["exit_chord"] for x in r["seams"]), ""],
        ["(iv) exit angle (deg), largest", max(x["exit_angle_deg"] for x in s["seams"]), max(x["exit_angle_deg"] for x in r["seams"]), ""],
        ["(v) max consecutive d_C, all pairs", cons["all_pairs"]["max_dC"], r["stored_lift"]["max_dC_all_pairs"], ""],
        ["(v) max consecutive d_C, without seam pairs", cons["without_seam_pairs"]["max_dC"], r["stored_lift"]["max_dC_without_seam_pairs"], ""],
        ["(iii) one-step residual, max", s["dynamics_residual_k1"]["maxima"]["all"]["value"], r["residual"]["maxima"]["solver_of_the_config"]["value"], f"time spacing {fmt(r['residual']['time_spacing'])}, solver of the config ({r['residual']['solver_of_the_config']['method']})"],
        ["(iii) one-step residual, max, dopri5 at rtol 1e-10", "", r["residual"]["maxima"]["dopri5_rtol_1e-10"]["value"], "same grid"],
        ["(vi) min ratio, d_1 >= 0.1", distortion[0.1]["min_ratio"], r["pairs"]["min_ratio_one_identification"]["0.1"]["min_ratio"], f"net of mesh {fmt(r['pairs']['mesh'])}"],
        ["(vi) min ratio, d_1 >= 0.5", distortion[0.5]["min_ratio"], r["pairs"]["min_ratio_one_identification"]["0.5"]["min_ratio"], "same net, coarser than the original one"],
        ["max Jacobian norm of E on K1", jac["E_max"], r["jacobian_spectral_norm_maxima"]["E"], f"{r['jacobian_spectral_norm_maxima']['n_points']} points"],
        ["max Jacobian norm of V on K1", jac["V_max"], r["jacobian_spectral_norm_maxima"]["V"], ""],
        ["max Jacobian norm of D on K1", jac["D_max"], r["jacobian_spectral_norm_maxima"]["D"], ""],
        ["diameter of the net of K1", diam["diameter_of_net"], r["pairs"]["diameter_of_net"], ""],
        ["stored report, reconstruction mean", s["exporter_reproduction"]["report_recomputed"]["reconstruction_mean"], rep["reconstruction_mean"], "float32"],
        ["stored report, reconstruction 95th percentile", s["exporter_reproduction"]["report_recomputed"]["reconstruction_p95"], rep["reconstruction_p95"], ""],
        ["stored report, reconstruction max", s["exporter_reproduction"]["report_recomputed"]["reconstruction_max"], rep["reconstruction_max"], ""],
        ["stored report, seam gap mean", s["exporter_reproduction"]["report_recomputed"]["seam_gap_mean"], rep["seam_gap_mean"], ""],
        ["stored report, seam gap max", s["exporter_reproduction"]["report_recomputed"]["seam_gap_max"], rep["seam_gap_max"], ""],
        ["regenerated positions against stored positions", s["exporter_reproduction"]["max_abs_difference_positions"], rep["regenerated_positions_max_abs_difference_to_stored"], "float32"],
        ["largest chord between stored diff and vfield tangents", tc["max_chord"], rep["stored_diff_vs_vfield_tangent_chord_max"], ""],
    ]
    if name == "rimless":
        guard = {g["rho"]: g for g in s["seam_gap_on_guard_interval"]}
        for g in r["seam_gap_on_guard_interval"]:
            rows.append([f"(ii) seam gap on the guard interval, rho = {g['rho']:g}, bound", guard[g["rho"]]["bound"], g["bound"], ""])
    out.append("### Recomputed values")
    out.append("")
    out.append("The column agreeing digits counts the leading significant digits on which the two values agree, from their relative difference; the values are printed to four digits.")
    out.append("")
    out.append(table(["quantity", "summary.json", "recomputed", "agreeing digits", "note"], [[q, a, b, agreement(a, b), note] for q, a, b, note in rows]))
    out.append("")

    out.append("### Reconstruction error by parameter region")
    out.append("")
    out.append(f"Net of {p['n_points']} points, largest consecutive chord {fmt(p['max_consecutive_chord'])}, mesh {fmt(p['mesh'])}, L_f = 1 + L_D L_E = {fmt(p['L_f'])}, L_f times the mesh = {fmt(p['L_f_times_mesh'])}.")
    out.append("")
    rows = []
    for row in p["regions"]:
        where = "" if row["attained_at"] is None else f"{row['attained_at'][0]} at {fmt(row['attained_at'][1])}"
        rows.append([row["region"], row["max_over_net"], where, row["bound"], 2.0 * row["bound"]])
    out.append(table(["region of K1", "max over net", "attained on", "bound", "2 delta for the distortion certificate"], rows))
    out.append("")
    L_D = p["L_D"]
    out.append(f"Diameter of K1 between {fmt(diam['diameter_of_net'])} and {fmt(diam['diameter_upper_bound'])}; 1 / L_D = {fmt(1.0 / L_D)}.")
    out.append("")
    def lower_constant(d, rho):
        if rho > diam["diameter_upper_bound"]:
            return "rho exceeds the diameter of K1"
        if rho <= 2.0 * d:
            return "rho does not exceed 2 delta"
        return (1.0 - 2.0 * d / rho) / L_D

    scales = (0.5, 1.0, 1.3) if name == "rimless" else (1.0, 2.0, 5.0)
    rows = []
    for row in p["regions"][-3:]:
        d = row["bound"]
        rows.append([row["region"], d] + [lower_constant(d, rho) for rho in scales])
    out.append(table(["region of K1", "delta", f"lower constant (1 - 2 delta / rho) / L_D at rho = {scales[0]:g}", f"rho = {scales[1]:g}", f"rho = {scales[2]:g}"], rows))
    out.append("")

    out.append("### Directions at the nearest points of the encoded cylinder end and the encoded arc start")
    out.append("")
    out.append(f"Chord between the unit direction at E(g_j, 1) and the unit direction at the nearest encoded arc point: {span([x['chord_cylinder_end_vs_nearest_arc_point'] for x in r['seams']])}. Chord between the unit direction at E(r(g_j), 0) and the unit direction at the nearest encoded cylinder point: {span([x['chord_arc_start_vs_nearest_cylinder_point'] for x in r['seams']])}. Exit chord of (iv), between the directions at E(g_j, 1) and E(r(g_j), 0): {span([x['exit_chord'] for x in r['seams']])}. Distance from E(g_j, 1) to the nearest encoded arc point: {span([x['value'] for x in net['nearest_encoded_arc_point_to_E_g1']])} at flow time {span([x['parameter'] for x in net['nearest_encoded_arc_point_to_E_g1']])}; from E(r(g_j), 0) to the nearest encoded cylinder point: {span([x['value'] for x in net['nearest_encoded_cylinder_point_to_E_r0']])} at s = {span([x['parameter'] for x in net['nearest_encoded_cylinder_point_to_E_r0']])}. All are pointwise values on a net (diagnostics).")
    out.append("")

    out.append("### Radii of the stored signature run and distances of the stored lift")
    out.append("")
    rows = [
        ["evaluation radius of the stored run (metadata)", float(meta["eval_radius"])],
        ["largest radius of the stored run, r_max (metadata)", float(meta["r_max"])],
        ["box size (metadata)", float(meta["boxsize"])],
        ["C (metadata)", float(meta["C"])],
        ["max consecutive d_C of the stored lift, all pairs", r["stored_lift"]["max_dC_all_pairs"]],
        ["max consecutive d_C of the stored lift, without seam pairs", r["stored_lift"]["max_dC_without_seam_pairs"]],
        ["largest position step of the stored lift", r["stored_lift"]["max_position_step"]],
        ["distance from E(K1) to the stored positions, max over net (lower bound of the Hausdorff distance in d_C)", net["maxima"]["position_distance_to_stored_positions"]["value"]],
        ["largest state step between consecutive stored arc samples", r["stored_lift"]["largest_state_step_within_arcs"]],
    ]
    out.append(table(["item", "value"], rows))
    out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    text = "\n".join(section(name, args.out_dir) for name in ("rimless", "compass")) + "\n"
    path = args.out_dir / "review" / "review_tables.md"
    path.write_text(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
