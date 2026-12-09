"""Tables of the Example 3 larger-cover check: table.md, summary_table.csv, rank_counts_by_length.csv.

python dec_cover_ex3_summarize.py --root <out-root>
"""
import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rule = json.load(open(root / "rule.json"))
    stored = list(csv.DictReader(open(root.parent / "archived_undecided" / "summary_table.csv")))

    def stored_cloud(label: str):
        """Cloud count (corrected map, F_2) of the stored cover at its largest stored threshold."""
        rows = [r for r in stored if r["run"] == label]
        r = max(rows, key=lambda x: float(x["r"]))
        return float(r["r"]), int(r["cloud_corrected_ge1"]), int(r["n_segments"])

    rows, bylen = [], []
    md = []
    md.append("| run | stride | C | stored box size | larger box size | beta1(Y) larger cover | h (h/2) | threshold t (offset r = t/2) | t > 2C | F_3: segments with rank >= 1 (of n), onset95, fraction at longest length, max rank | F_2: same | literal map equal to corrected | package check (F_3, F_2) | triangles with nonzero boundary at t | stored cover, cloud, at its largest threshold (below h) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rule["runs"]:
        lab = r["label"]
        sfile = root / lab / "summary.json"
        if not sfile.exists():
            md.append(f"| {lab} | {r['stride']} | {r['C']} | {r['stored_boxsize']} | {r['boxsize']} | not run | | | | | | | | | |")
            continue
        s = json.load(open(sfile))
        tri = {(t["threshold"], t["map"], t["field"]): (t["n_nonzero"], t["n"]) for t in s["triangles"]}
        pk = s["package_check"]
        st_t, st_c, st_n = stored_cloud(lab)
        for t in s["report_thresholds"]:
            cells = {}
            for p in (3, 2):
                for m in ("corrected", "literal"):
                    hd = s["headline"][f"cloud_{m}_F{p}_t{t}"]
                    cells[(m, p)] = hd
            eq = all(cells[("corrected", p)]["rank_ge1_by_length"] == cells[("literal", p)]["rank_ge1_by_length"] for p in (3, 2))
            ident = s["births_identical_between_maps"]
            def cell(p):
                hd = cells[("corrected", p)]
                on = hd["onset95"] if hd["onset95"] is not None else "none"
                return f"{hd['n_rank_ge1']} of {hd['n_segments']}, {on}, {hd['final_fraction']:.3f}, {hd['max_rank']}"
            tri_s = ", ".join(f"F_{p} {tri[(t, 'corrected', p)][0]} of {tri[(t, 'corrected', p)][1]}" for p in (3, 2))
            pk_s = f"{pk['F3']['n_equal']} of {pk['F3']['n_checked']}, {pk['F2']['n_equal']} of {pk['F2']['n_checked']}"
            beta = s["beta1_Y"]
            beta_s = f"{beta}" + ("" if beta == 1 else " (ranks not interpreted)")
            md.append(f"| {lab} | {s['stride']} | {s['C']} | {r['stored_boxsize']} | {s['boxsize']} | {beta_s} | {s['h']:.4f} ({s['h'] / 2:.4f}) | {t} ({t / 2:.5g}) | {'yes' if t > 2 * s['C'] else 'no'} | {cell(3)} | {cell(2)} | {'yes' if eq else 'no'} (births identical: F_3 {ident['F3']}, F_2 {ident['F2']}) | {pk_s} | {tri_s} | {st_c} of {st_n} at t = {st_t} |")
            for p in (3, 2):
                for m in ("corrected", "literal"):
                    hd = cells[(m, p)]
                    rows.append({"run": lab, "set": r["set"], "regime": r["regime"], "stride": s["stride"], "C": s["C"],
                                 "stored_boxsize": r["stored_boxsize"], "boxsize": s["boxsize"], "sb_radius": s["sb_radius"],
                                 "beta1_Y": beta, "n_boxes_Y": s["n_boxes_Y"], "h": s["h"], "h_offset": s["h"] / 2,
                                 "h_class": s["h_class"], "threshold": t, "offset_radius": t / 2, "t_gt_2C": t > 2 * s["C"],
                                 "map": m, "field": p, "n_rank_ge1": hd["n_rank_ge1"], "n_segments": hd["n_segments"],
                                 "onset95": hd["onset95"], "final_fraction": hd["final_fraction"], "max_rank": hd["max_rank"],
                                 "maps_identical_births": ident[f"F{p}"],
                                 "package_check_equal": pk[f"F{p}"]["n_equal"], "package_check_n": pk[f"F{p}"]["n_checked"],
                                 "tri_nonzero": tri[(t, m, p)][0], "tri_n": tri[(t, m, p)][1],
                                 "edges_box_distance_ge2": s["n_edges_box_distance_ge2"],
                                 "edges_annotation_differs_mod_p": s["n_edges_annotation_differs_mod_p"][f"F{p}"],
                                 "unmapped_edges": s["n_unmapped_edges"][m]})
                    for L, c, n in zip(s["lengths"], hd["rank_ge1_by_length"], s["runs_per_length"]):
                        bylen.append({"run": lab, "threshold": t, "offset_radius": t / 2, "map": m, "field": p,
                                      "segment_length": L, "n_rank_ge1": c, "n_segments": n})
    with open(root / "summary_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(root / "rank_counts_by_length.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bylen[0].keys()))
        w.writeheader(); w.writerows(bylen)
    (root / "table_rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
