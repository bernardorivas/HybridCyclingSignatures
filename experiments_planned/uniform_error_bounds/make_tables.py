"""Markdown tables from the summary.json files written by uniform_error_bounds.py.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/make_tables.py --out-dir <abs path of the output directory>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def fmt(value, digits=4):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.replace("|", "\\|")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if math.isnan(value):
        return "n/a"
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or abs(value) < 1e-3:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def section(summary, out_dir):
    name = summary["system"]
    lip = summary["lipschitz"]
    k1 = summary["k1"]
    out = [f"## {name}", ""]
    out.append(f"Supremum of the GELU derivative used: {lip['gelu_derivative_supremum']:.10f}; largest absolute value of the derivative on a grid of 2400001 points of [-12, 12]: {lip['gelu_derivative_max_abs_on_grid']:.10f}. Implementation checks (largest absolute differences): " + ", ".join(f"{k} {fmt(v)}" for k, v in summary["implementation_checks"].items()) + ".")
    out.append("")

    out.append("### Lipschitz bounds")
    out.append("")
    rows = []
    jac = summary["jacobian_spectral_norms_on_coarse_net_of_k1"]
    empirical = {"encoder": jac["E_max"], "vfield": jac["V_max"], "decoder": jac["D_max"]}
    for net in ("encoder", "vfield", "decoder"):
        entry = lip["networks"][net]
        rows.append([net, " x ".join(fmt(s, 5) for s in entry["layer_upper_bounds"]), entry["mlp_lipschitz_bound"], entry["skip_connection_norm"], entry["lipschitz_bound"], empirical[net]])
    out.append(table(["network", "layer spectral-norm bounds", "MLP bound", "skip norm", "global Lipschitz bound", "max Jacobian norm on K1 (diagnostic)"], rows))
    out.append("")
    out.append(f"tau = {fmt(lip['tau'])}, L_V tau = {fmt(lip['L_V_tau'], 5)}, exp(L_V tau) = {fmt(lip['flow_lipschitz_bound_exp_L_V_tau'])}. Minimum singular value of the Jacobian of E on the coarse net of K1 (diagnostic): {fmt(jac['E_sigma_min'])}. Maximum of the norm of J_D J_E - I on the coarse net (diagnostic): {fmt(jac['DE_minus_identity_max'])}. Coarse net: {jac['n_points']} points.")
    out.append("")

    out.append("### Declared set K1 and its net")
    out.append("")
    traj = summary["trajectory"]
    out.append(table(
        ["item", "value"],
        [
            ["initial condition", ", ".join(fmt(v) for v in traj["initial_condition"])],
            ["impacts", traj["n_impacts"]],
            ["flight times", ", ".join(fmt(v, 5) for v in traj["flight_times"])],
            ["length of K1 (estimate)", k1["k1_length_estimate"]],
            ["net points", k1["n_net_points"]],
            ["mesh delta (target)", k1["delta_target"]],
            ["half of the largest consecutive chord of the net", k1["half_max_consecutive_chord"]],
            ["largest speed on the arcs", k1["arc_speed_max"]],
            ["impact difference, reference against looser tolerance", traj["impact_difference_reference_vs_looser_tolerance"]],
            ["arc difference, reference against looser tolerance", traj["arc_difference_reference_vs_looser_tolerance"]],
            ["impact difference, reference against the exporter's solver", traj["impact_difference_reference_vs_exporter"]],
            ["norm of the Jacobian of the reset on the guard at the impacts (numerical)", ", ".join(fmt(v) for v in traj["reset_jacobian_norm_on_guard_at_impacts"])],
            ["regenerated lift against stored positions, largest absolute difference", summary["exporter_reproduction"]["max_abs_difference_positions"]],
        ],
    ))
    out.append("")

    out.append("### Bounds")
    out.append("")
    rows = [[r["quantity"], r["declared_set"], r["max_over_net"], r["mesh"], r["L_f"], r["bound"], r["status"]] for r in summary["bounds_table"]]
    out.append(table(["quantity", "declared set", "max over net", "mesh", "L_f", "bound", "status"], rows))
    out.append("")

    out.append("### Seams")
    out.append("")
    rows = []
    for s, a, b in zip(summary["seams"], k1["distance_from_E_g1_to_encoded_arcs"], k1["distance_from_E_r0_to_encoded_cylinders"]):
        rows.append([s["impact"], s["seam_gap"], a["value"], f"{a['where']['piece']} at t = {fmt(a['where']['parameter'])}", b["value"], f"{b['where']['piece']} at s = {fmt(b['where']['parameter'])}", s["entry_angle_deg"], s["entry_chord"], s["exit_angle_deg"], s["exit_chord"]])
    out.append(table(["impact", "seam gap", "dist(E(g,1), encoded arcs)", "attained on", "dist(E(r(g),0), encoded cylinders)", "attained on", "entry angle (deg)", "entry chord", "exit angle (deg)", "exit chord"], rows))
    out.append("")

    out.append("### Reconstruction by piece (maximum over the net)")
    out.append("")
    with (out_dir / name / "k1_per_piece.csv").open() as fh:
        pieces = list(csv.DictReader(fh))
    C = float(summary["arguments"]["C"])
    rows = []
    for p in pieces:
        h = 0.01 if p["piece"].startswith("arc") else 1.0 / 51.0
        speed_max, speed_min, accel = float(p["latent_speed_max"]), float(p["latent_speed_min"]), float(p["latent_acceleration_max"])
        rows.append([p["piece"], int(p["n_points"]), float(p["reconstruction_raw"]), float(p["reconstruction_raw_at"]), float(p["reconstruction_quotient_aware"]), float(p["position_distance_to_stored_lift"]), float(p["dC_distance_to_stored_lift_diff"]), float(p["dC_distance_to_stored_lift_vfield"]), float(p["vfield_direction_chord"]), speed_min, speed_max, accel, h, accel * h / (2.0 * speed_min), max(speed_max * h, 2.0 * C * accel * h / speed_min)])
    out.append(table(["piece", "net points", "rec raw", "at parameter", "rec quotient-aware", "position distance to stored lift", "d_C distance to stored lift (diff)", "d_C distance to stored lift (vfield)", "vfield direction chord", "v_min", "V", "A", "h", "A h / (2 v_min)", "max(V h, 2 C A h / v_min)"], rows))
    out.append("")
    out.append("The columns v_min, V, A are the minimum and maximum of the latent speed and the maximum of the latent acceleration over the net of the piece (diagnostics); h is the sampling step of the stored lift on the piece (0.01 on arcs, 1/51 on cylinders); the last column is the bound of Theorem (Finite-difference tangent approximation) with these values, valid only when A h / (2 v_min) < 1.")
    out.append("")
    diameter = out_dir / name / "k1_diameter.json"
    if diameter.exists():
        d = json.loads(diameter.read_text())
        out.append(f"Diameter of K1 in the relaxed coordinates: between {fmt(d['diameter_of_net'])} and {fmt(d['diameter_upper_bound'])} (net of mesh {fmt(d['mesh'])}, {d['n_points']} points). Distances between the identified pairs (g_j, 1), (r(g_j), 0): " + ", ".join(fmt(v) for v in d["distance_between_identified_pairs"]) + ".")
        out.append("")
    corners = out_dir / name / "corner_arcs_to_stored_lift.csv"
    with corners.open() as fh:
        crow = list(csv.DictReader(fh))
    out.append(f"Corner arcs of the corner-filled trace against the stored lift: largest d_C distance {fmt(max(float(r['bound_dC_to_stored_diff']) for r in crow))} (diff tangents) and {fmt(max(float(r['bound_dC_to_stored_vfield']) for r in crow))} (vfield tangents), including the term C theta / 4000 for the mesh of the arc parameter; entry corners alone {fmt(max(float(r['bound_dC_to_stored_diff']) for r in crow if r['corner'] == 'entry'))} (diff).")
    out.append("")

    out.append("### Reconstruction by region, from the decimated profile (diagnostic)")
    out.append("")
    with (out_dir / name / "k1_profile_decimated.csv").open() as fh:
        prof = list(csv.DictReader(fh))
    regions = [("arc", 0.0, 0.05), ("arc", 0.05, 0.1), ("arc", 0.1, 0.2), ("arc", 0.2, 1e9), ("cyl", 0.0, 0.5), ("cyl", 0.5, 0.9), ("cyl", 0.9, 0.95), ("cyl", 0.95, 1.0001)]
    rows = []
    for kind, lo, hi in regions:
        sel = [float(r["reconstruction_raw"]) for r in prof if r["piece_kind"] == kind and lo <= float(r["parameter"]) < hi]
        selq = [float(r["reconstruction_quotient_aware"]) for r in prof if r["piece_kind"] == kind and lo <= float(r["parameter"]) < hi]
        label = ("flow time since the arc start" if kind == "arc" else "cylinder coordinate s") + f" in [{lo:g}, {'end' if hi > 1e8 else format(min(hi, 1.0), 'g')}" + ("]" if hi > 1e8 or hi > 1.0 else ")")
        rows.append([kind, label, len(sel), max(sel) if sel else None, max(selq) if selq else None])
    out.append(table(["pieces", "region", "profile rows", "max rec raw", "max rec quotient-aware"], rows))
    out.append("")

    out.append("### Derived constants for Proposition (A scale-dependent distortion certificate)")
    out.append("")
    L_D = lip["L_D"]
    bt = {r["quantity"]: r for r in summary["bounds_table"]}
    d_raw = bt["(i) reconstruction |D(E(x)) - x|"]["bound"]
    d_q = bt["(i) quotient-aware reconstruction"]["bound"]
    rows = [["K1, raw", d_raw, 2 * d_raw, 1.0 / L_D], ["K1, quotient-aware", d_q, 2 * d_q, 1.0 / L_D]]
    for sigma in ("0.1", "0.2", "0.3", "0.5"):
        key = "(i) reconstruction, points of K1 at distance >= %s from every (g_j,1) and (r(g_j),0)" % sigma
        d = bt[key]["bound"]
        rows.append([f"K1 at seam distance >= {sigma}", d, 2 * d, 1.0 / L_D])
    out.append(table(["set", "certified delta", "2 delta (smallest admissible scale rho)", "1 / L_D (limit of the lower constant)"], rows))
    out.append("")
    d = bt["(i) reconstruction, points of K1 at distance >= 0.3 from every (g_j,1) and (r(g_j),0)"]["bound"]
    out.append("Lower constant (1 - 2 delta / rho) / L_D on the set at seam distance >= 0.3: " + ", ".join(f"rho = {rho:g}: {fmt((1 - 2 * d / rho) / L_D)}" for rho in (0.25, 0.5, 1.0) if rho > 2 * d) + ("." if any(rho > 2 * d for rho in (0.25, 0.5, 1.0)) else "none of rho = 0.25, 0.5, 1 exceeds 2 delta."))
    out.append("")

    out.append("### One-step residual on K1 (diagnostic)")
    out.append("")
    res = summary["dynamics_residual_k1"]
    rows = [[key, val["value"], val["where"]["parameter"] if val["where"] else None] for key, val in res["maxima"].items()]
    out.append(table(["steps", "max residual", "suspended time of the source point"], rows))
    out.append("")
    lim = res["one_sided_limits_at_exit_seams"]
    out.append(f"Grid: {res['n_grid']} suspended times, spacing {fmt(res['dt'])}. Latent flow: {res['latent_flow']}; largest difference between 5 and 40 RK4 steps on the checked blocks: {fmt(res['max_difference_rk4_5_vs_40_steps'])}. One-sided limits at the exit seams: target E(g,1) between {fmt(min(v['residual_target_g1'] for v in lim))} and {fmt(max(v['residual_target_g1'] for v in lim))}, target E(r(g),0) between {fmt(min(v['residual_target_r0'] for v in lim))} and {fmt(max(v['residual_target_r0'] for v in lim))}.")
    out.append("")

    out.append("### Stored lift: consecutive d_C distances at stride 1, C = 0.3")
    out.append("")
    rows = []
    for key, entry in summary["stored_lift_consecutive_dC"].items():
        for sel, val in entry.items():
            rows.append([key, sel, val["n_pairs"], val["max_dC"], val["max_position_step"], val["max_tangent_chord"], val["max_C_tangent_chord"]])
    out.append(table(["tangents", "pairs", "count", "max d_C", "max position step", "max tangent chord", "C times max tangent chord"], rows))
    out.append("")
    out.append(f"Reverse directed distances (each stored sample to the net of the encoded K1): positions {fmt(k1['reverse_position_distance_max'])}; d_C with diff tangents {fmt(k1['reverse_dC_diff_max'])}; d_C with vfield tangents {fmt(k1['reverse_dC_vfield_max'])}.")
    out.append("")

    out.append("### Lower distortion on the coarse net (diagnostic)")
    out.append("")
    rows = [[r["metric"], r["rho_0"], r["n_coarse_points"], r["coarse_mesh"], r["min_ratio"], f"{r['min_ratio_x']} / {r['min_ratio_y']}", r["min_latent_distance"], r["separation_bound_for_pairs_at_distance_rho_0_plus_2_mesh"]] for r in summary["lower_distortion"]]
    out.append(table(["distance", "rho_0", "coarse points", "coarse mesh", "min ratio", "attained at", "min latent distance", "min latent distance - 2 L_E mesh"], rows))
    out.append("")

    out.append("### K2 (random samples, diagnostics)")
    out.append("")
    rows = []
    for e in summary["k2"]:
        rows.append([e["rho"], e["n_arc_samples"], e["n_cylinder_samples"], e["reconstruction_raw_max_arcs"], e["reconstruction_raw_max_cylinders"], e["reconstruction_quotient_aware_max_arcs"], e["reconstruction_quotient_aware_max_cylinders"], e["seam_gap_min"], e["seam_gap_max"], max(e["residual_max_arc_samples"], e["residual_max_cylinder_samples"]), max(e["jacobian_arcs"]["E_max"], e["jacobian_cylinders"]["E_max"]), max(e["jacobian_arcs"]["V_max"], e["jacobian_cylinders"]["V_max"]), max(e["jacobian_arcs"]["D_max"], e["jacobian_cylinders"]["D_max"])])
    out.append(table(["rho", "arc samples", "cylinder samples", "rec raw, arcs", "rec raw, cylinders", "rec quotient-aware, arcs", "rec quotient-aware, cylinders", "seam gap min", "seam gap max", "one-step residual max", "max norm J_E", "max norm J_V", "max norm J_D"], rows))
    out.append("")
    if summary.get("seam_gap_on_guard_interval"):
        rows = [[e["rho"], e["omega_low"], e["omega_high"], e["n_points"], e["max_over_net"], e["mesh"], e["L_f"], e["bound"]] for e in summary["seam_gap_on_guard_interval"]]
        out.append("Seam gap on the guard interval of radius rho around the impacts (net bound, L_f = L_E (1 + cos 2 alpha)):")
        out.append("")
        out.append(table(["rho", "omega low", "omega high", "net points", "max over net", "mesh", "L_f", "bound"], rows))
        out.append("")

    rep = summary["exporter_reproduction"]["report_recomputed"]
    out.append("### Stored report recomputed (float32, exporter samples)")
    out.append("")
    out.append(table(["quantity", "value"], [[k, v] for k, v in rep.items() if not isinstance(v, list)]))
    out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    parts = []
    for name in ("rimless", "compass"):
        path = args.out_dir / name / "summary.json"
        if path.exists():
            parts.append(section(json.loads(path.read_text()), args.out_dir))
    (args.out_dir / "tables.md").write_text("\n".join(parts) + "\n")
    print(f"wrote {args.out_dir / 'tables.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
