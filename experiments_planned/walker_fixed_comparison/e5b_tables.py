#!/usr/bin/env python3
"""Tables of the E5b fixed-comparison runs (reads only outputs of e5b_driver.py and the E5b box-cover births).
Adapted from e5_tables.py (E5b box keys, arms instead of lanes, the set-level closing defect, the agreement of the
two rules, and the seed spread and arm comparison).
Writes outputs/walker_fixed_comparison_E5b_2026-11-19/{tables.md, summary_e5b.json, by_length_cited.csv,
spread_and_arms.json} (refuses to overwrite). Run from code/: .venv/bin/python experiments_planned/walker_fixed_comparison/e5b_tables.py"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5b_driver as D  # noqa: E402  (patches e5_driver.run_spec)
import analyze_segments as AS  # noqa: E402
import select_R as SR  # noqa: E402

KEY_LENGTHS = {"rimless": [150, 160, 170, 180, 190, 200, 210], "compass": [100, 110, 120, 130, 140, 150, 160]}
BOXK = "E5b_box_F43_cloud"


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def rules_agree(base, segs_all):
    """On thresholds common to both grids: segments admissible under both rules, and disagreements of the rank over
    F_43 and F_2 (g read from gcd.csv at each t with g_at)."""
    ps = np.load(base / "per_sample.npz")
    S = json.load(open(base / "summary.json"))
    info = {}
    for rule in AS.RULES:
        if "per_t" not in S["rules"].get(rule, {}):
            return None
        R = S["rules"][rule]["R"]
        rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
        pre = []
        for (s, l, _, sub), row in zip(segs_all, rows):
            if not sub:
                continue
            idx = slice(s - 1, s - 1 + l)
            pre.append((2 * (R - ps["Dmin"][idx].max()), ps["dstar"][idx].min() - R, AS.parse_changes(row["changes"])))
        info[rule] = (pre, set(float(x) for x in S["rules"][rule]["per_t"]))
    common = sorted(info["primary"][1] & info["secondary"][1])
    cells, dis = 0, {43: 0, 2: 0}
    for t in common:
        for (a1, e1, c1), (a2, e2, c2) in zip(info["primary"][0], info["secondary"][0]):
            if (t < a1) and (t <= e1) and (t < a2) and (t <= e2):
                cells += 1
                g1, g2 = AS.g_at(c1, t), AS.g_at(c2, t)
                for p in (43, 2):
                    dis[p] += AS.rank_one(g1, p) != AS.rank_one(g2, p)
    return {"common_thresholds": len(common), "t_range": [common[0], common[-1]] if common else None,
            "cells_admissible_under_both": cells, "disagreements_F43": dis[43], "disagreements_F2": dis[2]}


def run_record(run):
    spec = D.run_spec(run)
    base = spec["root"] / spec["name"]
    Y = json.load(open(base / "Y.json"))
    ref = json.load(open(base / "reference" / "reference_meta.json"))
    bt = json.load(open(base / "bridge_tail.json"))
    rec = {"run": run, "system": spec["system"], "arm": spec["arm"], "seed": spec["seed"], "cited_t": spec["cited"],
           "Y_written": Y["written"], "status": Y["status"], "R_P": Y["R_P"], "I": Y.get("I"),
           "reference": {"kept": ref["thinning"]["kept"], "gluing_gap": ref["gluing_gap_position"],
                         "closing_edge": ref["reference_steps"]["closing_edge"],
                         "max_step_excluding_closing": ref["reference_steps"]["max_excluding_closing"],
                         "guard_seam_dense": ref["guard_seam_dC_dense"], "latent_dim": ref["latent_dim"]},
           "bridge_tail": {k: v for k, v in bt.items() if k not in ("definition", "checkpoint", "written", "run")},
           "cech_bars_longest": Y["cech_bars_longest"], "rules": {}}
    bars = {p: SR.read_bars(base / "barcodes" / f"cech_F{p}_Rcap1.csv") for p in (2, 43)}
    rec["cech_F2_equals_F43"] = bool(bars[2].shape == bars[43].shape and np.array_equal(bars[2], bars[43]))
    rips = {p: SR.read_bars(base / "barcodes" / f"rips_F{p}_Rcap1.csv") for p in (2, 43)}
    for rule in AS.RULES:
        R = Y.get(f"R_{rule}")
        if R is not None:
            rec.setdefault("rips_beta1_at_2R", {})[rule] = {str(p): SR.beta1(rips[p], R) for p in (2, 43)}
    pm_path = base / "analysis" / "prepare_meta.json"
    if not pm_path.exists():
        for rule in AS.RULES:
            rec["rules"][rule] = {"R": Y.get(f"R_{rule}"), "status": "no analysis (Y.json status or checks)",
                                  "checks_passed": Y.get(f"checks_{rule}", {}).get("passed")}
        return rec
    pm = json.load(open(pm_path))
    sm = json.load(open(base / "analysis" / "summary.json"))
    ps = np.load(base / "analysis" / "per_sample.npz")
    bc_path = base / "analysis" / spec["box_out"]
    bc = json.load(open(bc_path)) if bc_path.exists() else None
    rows = list(csv.DictReader(open(base / "analysis" / "counts.csv")))
    t_c = spec["cited"]
    h = pm["bound_h"]
    rec.update({"h": h, "h_over_2": h / 2, "h_argmax_edge": pm["h_argmax_edge"], "Dmin": pm["Dmin"],
                "dstar_min_samples": pm["dstar_min"], "stored_lift_read": pm["stored_lift_read"]})
    D.D5.point_modules(spec)
    segs_all = AS.load_lift(spec["name"])[2]
    totals = {}
    for s, l, _, sub in segs_all:
        if sub:
            totals[l] = totals.get(l, 0) + 1
    edge_max = D.box_edge_max(spec)
    box = {}
    for key, path in spec["box"].items():
        b = D.D5.read_box(path, None)
        cnt = {}
        for (L, ri), birth in b.items():
            cnt[L] = cnt.get(L, 0) + (birth <= t_c)
        box[key] = {"by_length": cnt, "rank_one": sum(cnt.values()), "onset": AS.onset(cnt, totals),
                    "edge_max": edge_max[key], "cited_t_within_edge_max": t_c <= edge_max[key] + 1e-12}
    rec["box_at_cited"] = box
    rec["box_beta1_Y"] = {}
    for p in (43, 2):
        ms = spec["fin_dir"] / f"F{p}" / "modes_summary.json"
        rec["box_beta1_Y"][str(p)] = json.load(open(ms)).get("beta1_Y") if ms.exists() else None
    Dmin, dst = ps["Dmin"], ps["dstar"]
    for rule in AS.RULES:
        R = Y.get(f"R_{rule}")
        info = sm["rules"].get(rule, {})
        r = {"R": R, "checks_passed": Y.get(f"checks_{rule}", {}).get("passed"), "beta1": Y.get(f"beta1_at_R_{rule}"),
             "degree": Y.get(f"checks_{rule}", {}).get("degree_rounded"),
             "failing_reference_edges": Y.get(f"checks_{rule}", {}).get("reference_edges_failing_exact_condition")}
        if "per_t" not in info:
            r["status"] = info.get("status", "no ranks")
            rec["rules"][rule] = r
            continue
        per_t = info["per_t"]
        c = per_t[str(t_c)]
        r["cited"] = {k: c[k] for k in ("t", "offset_radius", "category", "segments", "admissible", "fraction_admissible",
                                        "F43_rank_one", "F2_rank_one", "index_histogram_admissible", "full_trajectory",
                                        "F43_onset_all", "F43_onset_among_admissible", "F2_onset_all",
                                        "F2_onset_among_admissible")}
        bl = {int(x["length"]): x for x in rows if x["rule"] == rule and abs(float(x["t"]) - t_c) < 1e-12}
        r["cited_by_length"] = {L: {"admissible": int(x["admissible"]), "F43": int(x["F43_rank_one"]), "F2": int(x["F2_rank_one"])} for L, x in bl.items()}
        fail_in = np.nonzero(Dmin + t_c / 2 >= R)[0]
        fail_edge = np.nonzero(R + t_c > dst)[0]
        r["cited_failing_samples"] = {"containment": int(len(fail_in)), "containment_range_1based": [int(fail_in.min()) + 1, int(fail_in.max()) + 1] if len(fail_in) else None,
                                      "edge": int(len(fail_edge)), "edge_range_1based": [int(fail_edge.min()) + 1, int(fail_edge.max()) + 1] if len(fail_edge) else None}
        grid = info["grid"]
        r["grid"] = {"t_first": grid[0] if grid else None, "t_last": grid[-1] if grid else None, "n": len(grid),
                     "largest_admissible_t": info["largest_admissible_t"]}
        full = [t for t in grid if per_t[str(t)]["admissible"] == per_t[str(t)]["segments"]]
        r["grid"]["t_all_admissible"] = [min(full), max(full)] if full else None
        r["grid"]["t_all_admissible_contiguous"] = bool(full) and len(full) == round((max(full) - min(full)) / 0.005) + 1
        if grid:
            c1 = per_t[str(grid[0])]
            r["first_grid"] = {k: c1[k] for k in ("t", "offset_radius", "admissible", "segments", "F43_rank_one", "F2_rank_one",
                                                  "F43_onset_all", "F43_onset_among_admissible", "F2_onset_all",
                                                  "F2_onset_among_admissible", "index_histogram_admissible")}
        idx_all, f43_ne_f2 = {}, 0
        for t in grid:
            for k, v in per_t[str(t)]["index_histogram_admissible"].items():
                idx_all[k] = idx_all.get(k, 0) + v
            f43_ne_f2 += per_t[str(t)]["F43_rank_one"] != per_t[str(t)]["F2_rank_one"]
        r["grid"]["index_histogram_over_grid"] = idx_all
        r["grid"]["thresholds_with_F43_ne_F2"] = f43_ne_f2
        full_adm = [t for t in grid if per_t[str(t)]["full_trajectory"]["adm"]]
        r["grid"]["full_trajectory_admissible_t"] = [min(full_adm), max(full_adm)] if full_adm else None
        r["grid"]["full_trajectory_g_on_admissible"] = sorted({per_t[str(t)]["full_trajectory"]["g"] for t in full_adm})
        if bc is not None and "per_t" in bc["rules"].get(rule, {}):
            tot = {}
            for t, cell in bc["rules"][rule]["per_t"].items():
                for key, v in cell.items():
                    if isinstance(v, dict):
                        a = tot.setdefault(key, {"thresholds": 0, "admissible_cells": 0, "agree_F43": 0, "agree_F2": 0, "ours1_box0": 0, "ours0_box1": 0, "t_max_compared": 0.0})
                        a["thresholds"] += 1
                        a["admissible_cells"] += v["admissible"]
                        a["agree_F43"] += v["agree_F43"]
                        a["agree_F2"] += v["agree_F2"]
                        a["ours1_box0"] += v["ours1_box0_F43"]
                        a["ours0_box1"] += v["ours0_box1_F43"]
                        a["t_max_compared"] = max(a["t_max_compared"], float(t))
            r["box_comparison_all_t"] = tot
            r["box_comparison_cited"] = bc["rules"][rule]["per_t"].get(str(t_c))
        for key in ("gcd_check", "edge_check"):
            p = base / "analysis" / rule / f"{key}.json"
            r[key] = json.load(open(p)) if p.exists() else None
        rec["rules"][rule] = r
    rec["rules_agree"] = rules_agree(base / "analysis", segs_all)
    return rec


def rng(vals):
    vals = [v for v in vals if v is not None]
    return [min(vals), max(vals)] if vals else None


def spread_and_arms(recs):
    out = {"by_arm_system_rule": {}, "arm_pairs_same_seed": {}}
    for arm in D.ARMS:
        for sysname in ("rimless", "compass"):
            rs = [r for r in recs if r["arm"] == arm and r["system"] == sysname]
            for rule in AS.RULES:
                xs = [r["rules"][rule] for r in rs]
                ok = [(r, x) for r, x in zip(rs, xs) if "cited" in x]
                out["by_arm_system_rule"][f"{arm}/{sysname}/{rule}"] = {
                    "runs": len(rs), "runs_with_ranks": len(ok),
                    "h_over_2": rng([r.get("h_over_2") for r in rs]), "R": rng([x["R"] for x in xs]),
                    "beta1_both_fields_1": sum(1 for x in xs if x["beta1"] and x["beta1"]["2"] == 1 and x["beta1"]["43"] == 1),
                    "fraction_admissible": rng([x["cited"]["fraction_admissible"] for _, x in ok]),
                    "F43_rank_one": rng([x["cited"]["F43_rank_one"] for _, x in ok]),
                    "F43_onset_all": [x["cited"]["F43_onset_all"] for _, x in ok],
                    "F43_onset_among_admissible": [x["cited"]["F43_onset_among_admissible"] for _, x in ok],
                    "F2_onset_among_admissible": [x["cited"]["F2_onset_among_admissible"] for _, x in ok],
                    "gluing_gap": rng([r["reference"]["gluing_gap"] for r in rs]),
                    "set_level_defect": rng([r["bridge_tail"]["tail_max_dC_to_rest_of_loop"] for r in rs]),
                }
    for sysname in ("rimless", "compass"):
        for k in range(1, 6):
            a = next(r for r in recs if r["arm"] == "spec" and r["system"] == sysname and r["seed"] == k)
            b = next(r for r in recs if r["arm"] == "e5_weights" and r["system"] == sysname and r["seed"] == k)
            cell = {}
            for rule in AS.RULES:
                xa, xb = a["rules"][rule], b["rules"][rule]
                if "cited" not in xa or "cited" not in xb:
                    cell[rule] = "ranks missing in one arm"
                    continue
                Ls = sorted(set(xa["cited_by_length"]) | set(xb["cited_by_length"]))
                d43 = max(abs(xa["cited_by_length"].get(L, {"F43": 0})["F43"] - xb["cited_by_length"].get(L, {"F43": 0})["F43"]) for L in Ls)
                dad = max(abs(xa["cited_by_length"].get(L, {"admissible": 0})["admissible"] - xb["cited_by_length"].get(L, {"admissible": 0})["admissible"]) for L in Ls)
                cell[rule] = {"max_abs_diff_F43_rank_one_by_length": d43, "max_abs_diff_admissible_by_length": dad,
                              "onset_all_spec_e5w": [xa["cited"]["F43_onset_all"], xb["cited"]["F43_onset_all"]],
                              "onset_admissible_spec_e5w": [xa["cited"]["F43_onset_among_admissible"], xb["cited"]["F43_onset_among_admissible"]],
                              "R_spec_e5w": [xa["R"], xb["R"]]}
            out["arm_pairs_same_seed"][f"{sysname}/seed{k}"] = cell
    return out


def md_tables(recs, sp):
    L = ["# E5b walker runs in fixed comparison spaces: tables\n",
         "Generated by `e5b_tables.py`. t is the package threshold, r = t/2 the offset radius, h the largest consecutive d_C of the stored lift (C = 0.3), offset bound h/2. Rows at t > h are category (a) (cloud computation). F_43 first, F_2 alongside. Box cover: E5b final, data-built, mode cloud, corrected map.\n",
         "## Comparison spaces and closing of the encoded loop\n",
         "| run | ref points | gap at s = 1 (pos) | closing edge (d_C) | bridge closest to E(x*,0): pos at s, d_C at s | set-level defect (tail d_C, pos) | longest Cech bar F_43 | Cech F_2 = F_43 | R_P | I | R primary, secondary | beta_1 F_2, F_43 primary / secondary | checks primary / secondary | box beta_1(Y) F_43, F_2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        bars = r["cech_bars_longest"]["43"]
        b = bars[0] if bars else None
        bar = f"[{b[0]:.4f}, {b[1] if isinstance(b[1], str) else f'{b[1]:.4f}'})" if b else "none"
        I = f"({r['I'][0]:.4f}, {r['I'][1]:.4f}]" if r["I"] else "none"
        rp, rs = r["rules"]["primary"], r["rules"]["secondary"]
        bb = lambda x: "n/a" if not x.get("beta1") else f"{x['beta1']['2']}, {x['beta1']['43']}"  # noqa: E731
        t = r["bridge_tail"]
        L.append(f"| {r['run']} | {r['reference']['kept']} | {r['reference']['gluing_gap']:.4f} | {r['reference']['closing_edge']:.4f} | {t['closest_position']:.4f} at {t['s_closest_position']:.3f}, {t['closest_dC']:.4f} at {t['s_closest_dC']:.3f} | {t['tail_max_dC_to_rest_of_loop']:.4f}, {t['tail_max_position_to_rest_of_loop']:.4f} | {bar} | {r['cech_F2_equals_F43']} | {r['R_P']:.4f} | {I} | {f4(rp['R'])}, {f4(rs['R'])} | {bb(rp)} / {bb(rs)} | {rp['checks_passed']} / {rs['checks_passed']} | {r.get('box_beta1_Y', {}).get('43')}, {r.get('box_beta1_Y', {}).get('2')} |")
    L.append("\n## Cited threshold (rimless t = 0.275, r = 0.1375; compass t = 0.435, r = 0.2175)\n")
    L.append("| run | rule | R | h (h/2) | category | admissible of all (percent) | rank one F_43 / F_2 | index histogram (admissible) | onset all / admissible, F_43 (F_2) | full trajectory adm, g | failing samples: containment (range), edge | box F_43: rank one, onset | box F_2: rank one, onset | agreement on admissible, F_43 box (F_2 box) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for rule in AS.RULES:
            x = r["rules"][rule]
            if "cited" not in x:
                L.append(f"| {r['run']} | {rule} | {f4(x['R'])} | {f4(r.get('h'))} | | {x.get('status')} | | | | | | | | |")
                continue
            c, fs = x["cited"], x["cited_failing_samples"]
            b43, b2 = r["box_at_cited"]["E5b_box_F43_cloud"], r["box_at_cited"]["E5b_box_F2_cloud"]
            bcc = x.get("box_comparison_cited") or {}
            g43, g2 = bcc.get("E5b_box_F43_cloud"), bcc.get("E5b_box_F2_cloud")
            agr = (f"{g43['agree_F43']} of {g43['admissible']}" if isinstance(g43, dict) else str(g43)) + " (" + (f"{g2['agree_F2']} of {g2['admissible']}" if isinstance(g2, dict) else str(g2)) + ")"
            L.append(f"| {r['run']} | {rule} | {x['R']:.4f} | {r['h']:.4f} ({r['h_over_2']:.4f}) | {c['category']} | {c['admissible']} of {c['segments']} ({100 * c['fraction_admissible']:.1f}) | {c['F43_rank_one']} / {c['F2_rank_one']} | {json.dumps(c['index_histogram_admissible'], sort_keys=True)} | {c['F43_onset_all']} / {c['F43_onset_among_admissible']} ({c['F2_onset_all']} / {c['F2_onset_among_admissible']}) | {c['full_trajectory']['adm']}, {c['full_trajectory']['g']} | {fs['containment']} ({fs['containment_range_1based']}), {fs['edge']} | {b43['rank_one']}, {b43['onset']} | {b2['rank_one']}, {b2['onset']} | {agr} |")
    L.append("\n## Counts by length at the cited threshold (rank one over F_43, F_2 marked where different, / admissible)\n")
    for sysname in ("rimless", "compass"):
        Ls = KEY_LENGTHS[sysname]
        L.append(f"\n{sysname}: lengths {Ls}\n")
        L.append("| run | rule | " + " | ".join(str(x) for x in Ls) + " | box F_43 at the same lengths |")
        L.append("|---|---|" + "---|" * len(Ls) + "---|")
        for r in recs:
            if r["system"] != sysname:
                continue
            bx = r["box_at_cited"]["E5b_box_F43_cloud"]
            bxs = ", ".join(str(bx["by_length"].get(x, 0)) for x in Ls)
            for rule in AS.RULES:
                x = r["rules"][rule]
                if "cited_by_length" not in x:
                    L.append(f"| {r['run']} | {rule} | " + " | ".join("n/a" for _ in Ls) + f" | {bxs} |")
                    continue
                cells = []
                for le in Ls:
                    b = x["cited_by_length"].get(le)
                    s = f"{b['F43']}" if b["F43"] == b["F2"] else f"{b['F43']} (F_2 {b['F2']})"
                    cells.append(f"{s} / {b['admissible']}")
                L.append(f"| {r['run']} | {rule} | " + " | ".join(cells) + f" | {bxs} |")
    L.append("\n## Grid above each run's bound (step 0.005 in t)\n")
    L.append("| run | rule | first t (r) | at first t: admissible, rank one F_43 / F_2, onset all / admissible F_43 | t with all segments admissible | largest admissible t | index histogram over the grid | thresholds with F_43 != F_2 | full trajectory admissible at t, g | box F_43 over the grid: thresholds, t max, admissible cells, ours 1 box 0 / ours 0 box 1 | box F_2 same | package F_2 same |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for rule in AS.RULES:
            x = r["rules"][rule]
            if "grid" not in x:
                L.append(f"| {r['run']} | {rule} | {x.get('status')} | | | | | | | | | |")
                continue
            g, fg = x["grid"], x.get("first_grid")
            fgs = "no grid" if not fg else f"{fg['admissible']}, {fg['F43_rank_one']} / {fg['F2_rank_one']}, {fg['F43_onset_all']} / {fg['F43_onset_among_admissible']}"
            ft = "none" if not fg else f"{fg['t']} ({fg['offset_radius']:.4f})"
            bca = x.get("box_comparison_all_t", {})

            def bs(key):
                v = bca.get(key)
                return "n/a" if not v else f"{v['thresholds']}, {v['t_max_compared']}, {v['admissible_cells']}, {v['ours1_box0']} / {v['ours0_box1']} (F_2 agree {v['agree_F2']})"
            L.append(f"| {r['run']} | {rule} | {ft} | {fgs} | {g['t_all_admissible']} | {g['largest_admissible_t']:.4f} | {json.dumps(g['index_histogram_over_grid'], sort_keys=True)} | {g['thresholds_with_F43_ne_F2']} | {g['full_trajectory_admissible_t']}, {g['full_trajectory_g_on_admissible']} | {bs('E5b_box_F43_cloud')} | {bs('E5b_box_F2_cloud')} | {bs('E5b_package_F2_stored')} |")
    L.append("\n## Checks and agreement of the two rules\n")
    L.append("| run | gcd check primary, secondary (mismatches / checked) | edge check primary, secondary (edges > 1e-9, margin) | rules agree: common thresholds, cells, disagreements F_43, F_2 |")
    L.append("|---|---|---|---|")
    for r in recs:
        gc, ec = [], []
        for rule in AS.RULES:
            x = r["rules"][rule]
            g = x.get("gcd_check")
            e = x.get("edge_check")
            gc.append("n/a" if not g else (g.get("skipped") or f"{g['mismatches']} / {g['segments_checked']}"))
            ec.append("n/a" if not e else (f"{e['edges_with_difference_gt_1e-9']}, {-e['max_over_points_of_distance_to_reference_minus_R (must be < 0)']:.4f}" if "edges_checked" in e else f"admissible {e.get('admissible_segments')}"))
        ra = r.get("rules_agree")
        ras = "n/a" if not ra else f"{ra['common_thresholds']}, {ra['cells_admissible_under_both']}, {ra['disagreements_F43']}, {ra['disagreements_F2']}"
        L.append(f"| {r['run']} | {', '.join(gc)} | {', '.join(ec)} | {ras} |")
    L.append("\n## Seed spread by arm, system and rule (cited threshold)\n")
    L.append("```\n" + json.dumps(sp["by_arm_system_rule"], indent=1) + "\n```\n")
    L.append("## Arms, same seed (cited threshold)\n")
    L.append("```\n" + json.dumps(sp["arm_pairs_same_seed"], indent=1) + "\n```\n")
    return "\n".join(L) + "\n"


def main():
    recs = [run_record(r) for r in D.E5B_RUNS]
    sp = spread_and_arms(recs)
    md = md_tables(recs, sp)  # everything is computed before the first file is written
    out = D.OUT
    for f in ("summary_e5b.json", "spread_and_arms.json", "by_length_cited.csv", "tables.md"):
        if (out / f).exists():
            raise FileExistsError(out / f)
    with open(out / "summary_e5b.json", "x") as fh:
        json.dump(recs, fh, indent=1, default=str)
    with open(out / "spread_and_arms.json", "x") as fh:
        json.dump(sp, fh, indent=1, default=str)
    with open(out / "by_length_cited.csv", "x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "rule", "R", "t", "length", "admissible", "F43_rank_one", "F2_rank_one", "E5b_box_F43_cloud", "E5b_box_F2_cloud", "E5b_package_F2"])
        for r in recs:
            for rule in AS.RULES:
                x = r["rules"][rule]
                for le, b in sorted(x.get("cited_by_length", {}).items()):
                    w.writerow([r["run"], rule, x["R"], r["cited_t"], le, b["admissible"], b["F43"], b["F2"],
                                r["box_at_cited"]["E5b_box_F43_cloud"]["by_length"].get(le, 0),
                                r["box_at_cited"]["E5b_box_F2_cloud"]["by_length"].get(le, 0),
                                r["box_at_cited"]["E5b_package_F2_stored"]["by_length"].get(le, 0)])
    with open(out / "tables.md", "x") as fh:
        fh.write(md)
    print((out / "tables.md").read_text())


if __name__ == "__main__":
    main()
