#!/usr/bin/env python3
"""Tables of the E5 fixed-comparison runs (reads only outputs of e5_driver.py and the E5 box-cover births).
Writes outputs/walker_fixed_comparison_E5_2026-11-19/{tables.md, summary_e5.json, by_length_cited.csv} (refuses to overwrite).
Run from code/: .venv/bin/python experiments_planned/walker_fixed_comparison/e5_tables.py"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_driver as D  # noqa: E402
import analyze_segments as AS  # noqa: E402

KEY_LENGTHS = {"rimless": [160, 170, 180, 190, 200], "compass": [110, 120, 130, 140, 150]}


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def onset(counts, totals):
    return AS.onset(counts, totals)


def run_record(run):
    spec = D.run_spec(run)
    base = spec["root"] / spec["name"]
    Y = json.load(open(base / "Y.json"))
    ref = json.load(open(base / "reference" / "reference_meta.json"))
    pm = json.load(open(base / "analysis" / "prepare_meta.json"))
    sm = json.load(open(base / "analysis" / "summary.json"))
    ps = np.load(base / "analysis" / "per_sample.npz")
    bc = json.load(open(base / "analysis" / "box_comparison_E5.json")) if (base / "analysis" / "box_comparison_E5.json").exists() else None
    bars = {p: D.SR.read_bars(base / "barcodes" / f"cech_F{p}_Rcap1.csv") for p in (2, 43)}
    same_bars = bool(bars[2].shape == bars[43].shape and np.array_equal(bars[2], bars[43]))
    rows = list(csv.DictReader(open(base / "analysis" / "counts.csv")))
    t_c = spec["cited"]
    h = pm["bound_h"]
    rec = {"run": run, "system": spec["system"], "lane": spec.get("lane"), "seed": spec.get("seed"), "cited_t": t_c,
           "h": h, "h_over_2": h / 2, "h_argmax_edge": pm["h_argmax_edge"], "Dmin": pm["Dmin"],
           "dstar_min_samples": pm["dstar_min"], "Y_written": Y["written"], "stored_lift_read": pm["stored_lift_read"],
           "reference": {"kept": ref["thinning"]["kept"], "gluing_gap": ref["gluing_gap_position"],
                         "closing_edge": ref["reference_steps"]["closing_edge"],
                         "max_step_excluding_closing": ref["reference_steps"]["max_excluding_closing"],
                         "guard_seam_dense": ref["guard_seam_dC_dense"]},
           "cech_F2_equals_F43": same_bars, "cech_longest_F43": Y["cech_bars_longest"]["43"][:3],
           "R_P": Y["R_P"], "I": Y.get("I"), "status": Y["status"], "rules": {}}
    totals = {}
    D.point_modules(spec)
    for s, l, _, sub in AS.load_lift(spec["name"])[2]:
        if sub:
            totals[l] = totals.get(l, 0) + 1
    # E5 box covers by length at the cited threshold
    box = {}
    for key, path in spec["box"].items():
        b = D.read_box(path, None)
        cnt = {}
        for (L, ri), birth in b.items():
            cnt[L] = cnt.get(L, 0) + (birth <= t_c)
        box[key] = {"by_length": cnt, "rank_one": sum(cnt.values()), "onset": onset(cnt, totals)}
    rec["box_at_cited"] = box
    Dmin, dst = ps["Dmin"], ps["dstar"]
    for rule in AS.RULES:
        R = Y.get(f"R_{rule}")
        info = sm["rules"].get(rule, {})
        r = {"R": R, "checks_passed": Y.get(f"checks_{rule}", {}).get("passed"),
             "beta1": Y.get(f"beta1_at_R_{rule}"), "degree": Y.get(f"checks_{rule}", {}).get("degree_rounded")}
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
                                                  "F43_onset_all", "F43_onset_among_admissible", "F2_onset_all", "index_histogram_admissible")}
        idx_all = {}
        f43_ne_f2 = 0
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
                        a = tot.setdefault(key, {"cells": 0, "admissible_cells": 0, "agree_F43": 0, "agree_F2": 0, "ours1_box0": 0, "ours0_box1": 0})
                        a["cells"] += 1
                        a["admissible_cells"] += v["admissible"]
                        a["agree_F43"] += v["agree_F43"]
                        a["agree_F2"] += v["agree_F2"]
                        a["ours1_box0"] += v["ours1_box0_F43"]
                        a["ours0_box1"] += v["ours0_box1_F43"]
            r["box_comparison_all_t"] = tot
            r["box_comparison_cited"] = bc["rules"][rule]["per_t"].get(str(t_c))
        rec["rules"][rule] = r
    return rec


def md_tables(recs):
    L = []
    L.append("# E5 walker runs in fixed comparison spaces: tables\n")
    L.append("Generated by `e5_tables.py`. t is the package threshold, r = t/2 the offset radius, h the largest consecutive d_C of the stored lift (C = 0.3), offset bound h/2. Every t reported is above h, category (a), cloud computation. F_43 first, F_2 alongside.\n")
    L.append("## Comparison spaces\n")
    L.append("| run | ref points | gluing gap | closing edge | longest Cech bar (R units, F_43) | Cech F_2 = F_43 | R_P | I | R primary | R secondary | beta_1 F_2, F_43 (primary / secondary) | checks primary / secondary |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        b = r["cech_longest_F43"][0] if r["cech_longest_F43"] else None
        bar = f"[{b[0]:.4f}, {b[1] if isinstance(b[1], str) else f'{b[1]:.4f}'})" if b else "none"
        I = f"({r['I'][0]:.4f}, {r['I'][1]:.4f}]" if r["I"] else "none"
        rp, rs = r["rules"]["primary"], r["rules"]["secondary"]
        bb = lambda x: "n/a" if not x["beta1"] else f"{x['beta1']['2']}, {x['beta1']['43']}"  # noqa: E731
        L.append(f"| {r['run']} | {r['reference']['kept']} | {r['reference']['gluing_gap']:.4f} | {r['reference']['closing_edge']:.4f} | {bar} | {r['cech_F2_equals_F43']} | {r['R_P']:.4f} | {I} | {f4(rp['R'])} | {f4(rs['R'])} | {bb(rp)} / {bb(rs)} | {rp['checks_passed']} / {rs['checks_passed']} |")
    L.append("\n## Cited threshold (rimless t = 0.275, r = 0.1375; compass t = 0.435, r = 0.2175)\n")
    L.append("| run | rule | R | h (h/2) | admissible of all (percent) | rank one F_43 / F_2 | index histogram (admissible) | onset all / admissible, F_43 (F_2) | full trajectory adm, g | failing samples: containment (range), edge | E5 box F_43 cloud: rank one, onset | agreement on admissible (F_43 box) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for rule in ("primary", "secondary"):
            x = r["rules"][rule]
            if "cited" not in x:
                L.append(f"| {r['run']} | {rule} | {f4(x['R'])} | {r['h']:.4f} ({r['h_over_2']:.4f}) | {x.get('status')} | | | | | | | |")
                continue
            c = x["cited"]
            fs = x["cited_failing_samples"]
            bx = r["box_at_cited"].get("E5_box_F43_cloud") or r["box_at_cited"].get("archived_box_F2")
            bcc = x.get("box_comparison_cited") or {}
            key = "E5_box_F43_cloud" if "E5_box_F43_cloud" in bcc else None
            agr = f"{bcc[key]['agree_F43']} of {bcc[key]['admissible']}" if key and isinstance(bcc[key], dict) else "n/a"
            L.append(f"| {r['run']} | {rule} | {x['R']:.4f} | {r['h']:.4f} ({r['h_over_2']:.4f}) | {c['admissible']} of {c['segments']} ({100 * c['fraction_admissible']:.1f}) | {c['F43_rank_one']} / {c['F2_rank_one']} | {json.dumps(c['index_histogram_admissible'], sort_keys=True)} | {c['F43_onset_all']} / {c['F43_onset_among_admissible']} ({c['F2_onset_all']} / {c['F2_onset_among_admissible']}) | {c['full_trajectory']['adm']}, {c['full_trajectory']['g']} | {fs['containment']} ({fs['containment_range_1based']}), {fs['edge']} | {bx['rank_one']}, {bx['onset']} | {agr} |")
    L.append("\n## Counts by length at the cited threshold (rank one F_43 = F_2 unless marked / admissible)\n")
    for sysname in ("rimless", "compass"):
        Ls = KEY_LENGTHS[sysname]
        L.append(f"\n{sysname}: lengths {Ls}\n")
        L.append("| run | rule | " + " | ".join(str(x) for x in Ls) + " | E5 box F_43 cloud at the same lengths |")
        L.append("|---|---|" + "---|" * len(Ls) + "---|")
        for r in recs:
            if r["system"] != sysname:
                continue
            bx = r["box_at_cited"].get("E5_box_F43_cloud") or r["box_at_cited"].get("archived_box_F2")
            bxs = ", ".join(str(bx["by_length"].get(x, 0)) for x in Ls)
            for rule in ("primary", "secondary"):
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
    L.append("| run | rule | first t (r) | at first t: admissible, rank one F_43 / F_2, onset all / admissible | t with all segments admissible | largest admissible t | index histogram over the grid | thresholds with F_43 != F_2 | full trajectory admissible at t, g | box comparison over the grid (F_43 box, admissible cells, disagreements ours 1 box 0 / ours 0 box 1) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        for rule in ("primary", "secondary"):
            x = r["rules"][rule]
            if "grid" not in x:
                L.append(f"| {r['run']} | {rule} | {x.get('status')} | | | | | | | |")
                continue
            g = x["grid"]
            fg = x.get("first_grid")
            fgs = "no grid" if not fg else f"{fg['admissible']}, {fg['F43_rank_one']} / {fg['F2_rank_one']}, {fg['F43_onset_all']} / {fg['F43_onset_among_admissible']}"
            ft = "none" if not fg else f"{fg['t']} ({fg['offset_radius']:.4f})"
            bca = x.get("box_comparison_all_t", {})
            key = "E5_box_F43_cloud" if "E5_box_F43_cloud" in bca else ("archived_box_F2" if "archived_box_F2" in bca else None)
            bcs = f"{bca[key]['admissible_cells']}, {bca[key]['ours1_box0']} / {bca[key]['ours0_box1']}" if key else "n/a"
            L.append(f"| {r['run']} | {rule} | {ft} | {fgs} | {g['t_all_admissible']} | {g['largest_admissible_t']:.4f} | {json.dumps(g['index_histogram_over_grid'], sort_keys=True)} | {g['thresholds_with_F43_ne_F2']} | {g['full_trajectory_admissible_t']}, {g['full_trajectory_g_on_admissible']} | {bcs} |")
    return "\n".join(L) + "\n"


def main():
    runs = D.E5_RUNS
    recs = [run_record(r) for r in runs]
    out = D.OUT
    with open(out / "summary_e5.json", "x") as fh:
        json.dump(recs, fh, indent=1, default=str)
    with open(out / "by_length_cited.csv", "x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "rule", "R", "t", "length", "admissible", "F43_rank_one", "F2_rank_one", "E5_box_F43_cloud", "E5_box_F2_cloud", "E5_package_F2"])
        for r in recs:
            for rule in ("primary", "secondary"):
                x = r["rules"][rule]
                for le, b in sorted(x.get("cited_by_length", {}).items()):
                    w.writerow([r["run"], rule, x["R"], r["cited_t"], le, b["admissible"], b["F43"], b["F2"],
                                r["box_at_cited"]["E5_box_F43_cloud"]["by_length"].get(le, 0),
                                r["box_at_cited"]["E5_box_F2_cloud"]["by_length"].get(le, 0),
                                r["box_at_cited"]["E5_package_F2_stored"]["by_length"].get(le, 0)])
    with open(out / "tables.md", "x") as fh:
        fh.write(md_tables(recs))
    print((out / "tables.md").read_text())


if __name__ == "__main__":
    main()
