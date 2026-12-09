"""E5b final (2026-11-19): Markdown tables for notes/2026-11-17/E5b-encoder-only.md from summary/summary.json.

Reads only. Prints the tables (or writes them to OUT_MD, refusing an existing file).
    python e5bfinal_tables.py [SUMMARY_DIR] [OUT_MD]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5bfinal_driver as DRV  # noqa: E402

ARM = {"encoder_only_spec": "spec", "encoder_only_e5_weights": "e5_weights"}
LENS = {"rimless": [170, 180, 190, 200], "phi007": [110, 120, 130, 140], "phi_3": [20, 40, 60, 80], "phi_3_fd": [20, 40, 60, 80]}
TOL = 1e-9


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def none(x):
    return "none" if x is None else str(x)


def get(counts, lane, exp, seed, t, source, field, mode, rank):
    for c in counts:
        if (c["lane"] == lane and c["experiment"] == exp and c["seed"] == seed and abs(c["t"] - t) <= TOL and c["source"] == source
                and c["field"] == field and c["mode"] == mode and str(c["rank"]) == str(rank)):
            return c
    return None


def at(c, lens):
    if c is None:
        return "n/a"
    m = dict(zip(c["lens"], c["counts"]))
    return ", ".join(str(m.get(L, "n/a")) for L in lens)


def onset(c):
    if c is None:
        return "n/a"
    for L, m, k in zip(c["lens"], c["n"], c["counts"]):
        if m and k / m >= 0.95:
            return str(L)
    return "none"


def main(sdir: Path, out_md: Path | None) -> None:
    S = json.loads((sdir / "summary.json").read_text())
    runs, counts, valid = S["runs"], S["counts"], S["validation"]
    L = []
    for exp in DRV.EXPS:
        lens = LENS[exp]
        R = [r for r in runs if r["experiment"] == exp]
        L.append(f"### {exp}: bounds and the stored threshold\n")
        L.append("| arm | seed | h | h/2 | largest consecutive pair | beta_1(Y) F_2, F_3, F_43 | stored t (r) | pairs with d_C >= t | stored onset / final | split | cloud | category |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in R:
            if r.get("watcher_status") != "done":
                L.append(f"| {ARM[r['lane']]} | {r['seed']} | not audited | | | | | | | | | |")
                continue
            b = ", ".join(none(r.get(f"beta1_Y_F{f}")) for f in (2, 3, 43))
            if r.get("stored_category_ge1"):
                r = dict(r)
                r["stored_category"] = (f"rank 1: {r['stored_category']}; rank >= 1: {r['stored_category_ge1']} (stored {r['stored_ge1_onset_final']}, "
                                        f"split {r.get('stored_ge1_split_literal_onset_final')}, cloud {r.get('stored_ge1_cloud_literal_onset_final')})")
            L.append(f"| {ARM[r['lane']]} | {r['seed']} | {f4(r['bound_h'])} | {f4(r['h_over_2'])} | {r['bound_class']} | {b} | {r['stored_t']} ({r['stored_r']}) | "
                     f"{r['stored_violations']} of {r['n_consecutive_pairs']} | {r['stored_onset_final']} | {r['stored_split_onset_final']} | {r['stored_cloud_onset_final']} | {r['stored_category']} |")
        L.append("")
        L.append(f"### {exp}: first threshold above the bound, watcher-type counts (F_2, rank exactly 1, lengths {', '.join(map(str, lens))})\n")
        L.append("| arm | seed | t1 (r1) | t1 - h | t1 / box | source | curve lit | curve cor | split lit | split cor | cloud lit | cloud cor | onsets curve, split, cloud (cor) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in R:
            if r.get("watcher_status") != "done":
                continue
            src = r.get("t1_watcher_source")
            cells = [at(get(counts, r["lane"], exp, r["seed"], r["t1"], src, 2, m, 1), lens) for m in DRV_MODES]
            ons = ", ".join(onset(get(counts, r["lane"], exp, r["seed"], r["t1"], src, 2, m, 1)) for m in ("curve_corrected", "split_corrected", "cloud_corrected"))
            L.append(f"| {ARM[r['lane']]} | {r['seed']} | {r['t1']:.4f} ({r['t1'] / 2:.5f}) | {r['t1_margin']:.4f} | {r['t1_over_boxsize']:.2f} | {src} | " + " | ".join(cells) + f" | {ons} |")
        L.append("")
        two = [r for r in R if r.get("watcher_status") == "done" and r["beta1_Y_package"] >= 2]
        if two:
            L.append(f"### {exp}: covers with beta_1(Y) >= 2 at t1 (F_2, rank 2, rank 3 and rank >= 1)\n")
            L.append("| arm | seed | beta_1(Y) | t1 (r1) | source | curve cor rank >= 1 | cloud cor rank 2 | cloud cor rank 3 | cloud cor rank >= 1 | F_43 cloud rank 2 | F_43 cloud rank >= 1 | cloud literal rank >= 1 | onset rank >= 1: F_2 cloud cor, F_43 cloud, F_2 cloud lit |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for r in two:
                src = r.get("t1_watcher_source")
                g = lambda m, k: get(counts, r["lane"], exp, r["seed"], r["t1"], src, 2, m, k)
                g43 = lambda m, k: get(counts, r["lane"], exp, r["seed"], r["t1"], "rerun", 43, m, k)
                L.append(f"| {ARM[r['lane']]} | {r['seed']} | {r['beta1_Y_package']} | {r['t1']:.4f} ({r['t1'] / 2:.5f}) | {src} | {at(g('curve_corrected', 'ge1'), lens)} | "
                         f"{at(g('cloud_corrected', 2), lens)} | {at(g('cloud_corrected', 3), lens) if r['beta1_Y_package'] >= 3 else '-'} | {at(g('cloud_corrected', 'ge1'), lens)} | "
                         f"{at(g43('cloud_corrected', 2), lens)} | {at(g43('cloud_corrected', 'ge1'), lens)} | {at(g('cloud_literal', 'ge1'), lens)} | "
                         f"{onset(g('cloud_corrected', 'ge1'))}, {onset(g43('cloud_corrected', 'ge1'))}, {onset(g('cloud_literal', 'ge1'))} |")
            L.append("")
        L.append(f"### {exp}: fields at t1 (corrected map, rank exactly 1, lengths {', '.join(map(str, lens))})\n")
        L.append("| arm | seed | t1 (r1) | F_43 cloud | onset F_43 cloud / curve | onset F_3 cloud | F_2 cloud | onset F_2 cloud / curve | rank-one totals F_43, F_3, F_2 (cloud) | rank >= 1 onset F_43 cloud | F_2 equals the watcher |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in R:
            if r.get("watcher_status") != "done":
                continue
            g = lambda f, m, k=1: get(counts, r["lane"], exp, r["seed"], r["t1"], "rerun", f, m, k)
            V = [v for v in valid if v["lane"] == r["lane"] and v["experiment"] == exp and v["seed"] == r["seed"] and v["variant"] in ("curve_corrected", "cloud_corrected")]
            eq = "n/a" if not V else ("yes" if all(v.get("counts_equal_watcher_at_t1", True) and v["segments_identical_births"] == v["segments"] for v in V) else "NO")
            if V and not V[0]["watcher_has_t1"]:
                eq = f"births up to {V[0]['births_compared_up_to']}: " + ("yes" if all(v["segments_identical_births"] == v["segments"] for v in V) else "NO")
            tot = ", ".join(none(r.get(f"t1_total_F{f}_cloud_corrected")) for f in (43, 3, 2))
            ge1 = onset(g(43, "cloud_corrected", "ge1")) if r["beta1_Y_package"] >= 2 else "="
            L.append(f"| {ARM[r['lane']]} | {r['seed']} | {r['t1']:.4f} ({r['t1'] / 2:.5f}) | {at(g(43, 'cloud_corrected'), lens)} | {onset(g(43, 'cloud_corrected'))} / {onset(g(43, 'curve_corrected'))} | "
                     f"{onset(g(3, 'cloud_corrected'))} | {at(g(2, 'cloud_corrected'), lens)} | {onset(g(2, 'cloud_corrected'))} / {onset(g(2, 'curve_corrected'))} | {tot} | {ge1} | {eq} |")
        L.append("")
        for t in DRV.CITED[exp]:
            Rt = [r for r in R if r.get("watcher_status") == "done" and r["bound_h"] < t]
            L.append(f"### {exp}: cited t = {t} (r = {t / 2}), runs with h < t ({len(Rt)} of {len([r for r in R if r.get('watcher_status') == 'done'])})\n")
            if not Rt:
                L.append("No run has its bound below this threshold.\n")
                continue
            L.append("| arm | seed | h | t - h | F_43 cloud | onset F_43 cloud / curve | onset F_3 cloud | onset F_2 cloud | package (stored, F_2) onset | totals F_43, F_2 (cloud) |")
            L.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in Rt:
                g = lambda f, m, src="rerun": get(counts, r["lane"], exp, r["seed"], t, src, f, m, 1)
                pk = get(counts, r["lane"], exp, r["seed"], t, "package_stored", 2, "package", 1)
                L.append(f"| {ARM[r['lane']]} | {r['seed']} | {r['bound_h']:.4f} | {t - r['bound_h']:.4f} | {at(g(43, 'cloud_corrected'), lens)} | {onset(g(43, 'cloud_corrected'))} / {onset(g(43, 'curve_corrected'))} | "
                         f"{onset(g(3, 'cloud_corrected'))} | {onset(g(2, 'cloud_corrected'))} | {onset(pk) if pk else 'no stored value'} | "
                         f"{none(r.get(f't{t}_total_F43_cloud_corrected'))}, {none(r.get(f't{t}_total_F2_cloud_corrected'))} |")
            L.append("")
    # spread over seeds per arm
    L.append("### Spread over seeds, per arm\n")
    L.append("| arm | experiment | h min / median / max | h/2 min / max | t1 min / max | beta_1(Y) (seeds 1..5) | onset at t1, F_43 cloud, rank 1 (seeds 1..5) | onset at t1, F_43 cloud, rank >= 1 (seeds 1..5) | onset at the cited t, F_43 cloud (seeds 1..5) | stored category (seeds 1..5) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for lane in ARM:
        for exp in DRV.EXPS:
            sp = S["spread"].get(f"{lane}/{exp}")
            if not sp or not sp["seeds"]:
                continue
            hb, t1 = sp["bound_h"], sp["t1"]
            R = [r for r in runs if r["lane"] == lane and r["experiment"] == exp and r.get("watcher_status") == "done"]
            ge1 = [r.get("t1_onsetge1_F43_cloud_corrected") if r["beta1_Y_package"] >= 2 else r.get("t1_onset_F43_cloud_corrected") for r in R]
            cited = "; ".join(f"t = {t}: " + str([r.get(f't{t}_onset_F43_cloud_corrected') if r['bound_h'] < t else 'below h' for r in R]) for t in DRV.CITED[exp]) or "n/a"
            L.append(f"| {ARM[lane]} | {exp} | {hb['min']:.4f} / {hb['median']:.4f} / {hb['max']:.4f} | {hb['min'] / 2:.4f} / {hb['max'] / 2:.4f} | {t1['min']:.4f} / {t1['max']:.4f} | "
                     f"{sp['beta1_Y']} | {[none(x) for x in sp['onset_t1_F43_cloud']['values']]} | {[none(x) for x in ge1]} | {cited} | {sp['stored_category']} |")
    L.append("")
    # arm comparison per seed
    L.append("### Arm comparison per seed (spec against e5_weights)\n")
    L.append("| experiment | seed | h spec / e5_weights | h/2 spec / e5_weights | class spec / e5_weights | beta_1(Y) spec / e5_weights | t1 spec / e5_weights | onset t1 F_43 cloud rank 1, spec / e5_weights | rank >= 1 | stored onset / final, spec and e5_weights | stored category spec / e5_weights |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in S["arm_comparison"]:
        if not c.get("complete"):
            L.append(f"| {c['experiment']} | {c['seed']} | incomplete | | | | | | | | |")
            continue
        g1 = lambda tag: c.get(f"t1_onsetge1_F43_cloud_corrected_{tag}") if (c.get(f"beta1_Y_package_{tag}") or 0) >= 2 else c.get(f"t1_onset_F43_cloud_corrected_{tag}")
        L.append(f"| {c['experiment']} | {c['seed']} | {c['bound_h_spec']:.4f} / {c['bound_h_e5w']:.4f} | {c['bound_h_spec'] / 2:.4f} / {c['bound_h_e5w'] / 2:.4f} | {c['bound_class_spec']} / {c['bound_class_e5w']} | "
                 f"{c['beta1_Y_package_spec']} / {c['beta1_Y_package_e5w']} | {c['t1_spec']:.4f} / {c['t1_e5w']:.4f} | {none(c['t1_onset_F43_cloud_corrected_spec'])} / {none(c['t1_onset_F43_cloud_corrected_e5w'])} | "
                 f"{none(g1('spec'))} / {none(g1('e5w'))} | {c['stored_onset_final_spec']} and {c['stored_onset_final_e5w']} | {c['stored_category_spec']} / {c['stored_category_e5w']} |")
    L.append("")
    txt = "\n".join(L) + "\n"
    if out_md:
        if out_md.exists():
            raise SystemExit(f"{out_md} exists")
        out_md.write_text(txt)
    print(txt)


DRV_MODES = ("curve_literal", "curve_corrected", "split_literal", "split_corrected", "cloud_literal", "cloud_corrected")

if __name__ == "__main__":
    a = sys.argv[1:]
    main(Path(a[0]) if a else DRV.OUT / "summary", Path(a[1]) if len(a) > 1 else None)
