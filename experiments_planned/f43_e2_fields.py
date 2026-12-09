"""E2 exact-suspension control over F_43, F_3 and F_2 (2026-11-19).

For every E2 cell and threshold of audit category (a) (above the curve-resolution bound, from
outputs/curve_hypothesis_audit_2026-11-18/E2/summary_rows.csv), recompute the rank counts by segment length with the
audit tool signature_modes.jl (modes curve and cloud, literal and corrected edge map; the corrected map is the one
reported, the literal map validates against the package), in the cell's own comparison space Y and with the stored
segment starts, over F_2, F_3 and F_43, and beta_1(Y) over F_2, F_3, F_43 and a rational proxy with
curve_hypothesis_audit/families/fu_prime_betti.jl. The audit tools are used unmodified.

    python f43_e2_fields.py plan                 write cells.json (cells, thresholds, lanes)
    python f43_e2_fields.py t3 RUN FIELD         one signature_modes.jl run
    python f43_e2_fields.py betti RUN            beta_1(Y) by field
    python f43_e2_fields.py indep RUN FIELD      independent_checks.jl against the T3 outputs (corrected map)
    python f43_e2_fields.py lane PHASE LANE      phase 1: F_2; phase 2: F_43, F_3, beta_1(Y); phase 3: indep F_43
    python f43_e2_fields.py validate             F_2 counts against the stored audit counts (exact equality)
    python f43_e2_fields.py summarize            table of counts by field (summary.md, summary_rows.csv)

Rules fixed before any rank was computed:
- cells and thresholds t: every row of class (a) in the E2 summary_rows.csv; t is the package threshold, the offset
  radius is r = t/2 and the bound h converts to h/2.
- comparison space: the cell's own Y (positions, tangents, boxsize, sb_radius, stride, r_max of the stored run).
- segments: the stored segment starts; radii: the stored report radii of the audit descriptor (which contain the
  thresholds), grid: the stored grid.
- fields F_2, F_3, F_43; F_2 runs first and must reproduce the stored F_2 counts exactly before F_3 and F_43 start.
- a count "differs between fields" when the vector (number of segments with rank 0, 1, ..., max_rank) differs at any
  stored length for the reported variant (corrected map), mode curve or cloud.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
TOOLS = HERE / "curve_hypothesis_audit"
AUD = HERE / "outputs/curve_hypothesis_audit_2026-11-18/E2"
OUT = HERE / "outputs/exact_suspension_control_2026-11-17/f43_2026-11-19"
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = str(CODE / "period_doubling/julia")
FIELDS = [2, 3, 43]
MODES = "curve,cloud"
MAPS = "literal,corrected"


def load_cells() -> dict:
    rows = list(csv.DictReader(open(AUD / "summary_rows.csv")))
    cells: dict = {}
    for r in rows:
        if not r["class"].startswith("(a)"):
            continue
        c = cells.setdefault(r["run"], {"run": r["run"], "thresholds": [], "h": float(r["h_max_consecutive"]),
                                        "class": {}, "beta1_Y_audit": int(r["beta1_Y"])})
        c["thresholds"].append(float(r["r"]))
        c["class"][r["r"]] = r["class"]
    for run, c in cells.items():
        D = json.loads((AUD / run / "descriptor.json").read_text())
        sd = Path(D["stored_dir"])
        pref = D["stored_prefix"]
        c.update(positions=D["positions"], tangents=D["tangents"], boxsize=D["boxsize"], sb_radius=D["sb_radius"],
                 stride=int(D.get("stride", 1)), r_max=D["r_max"], report_radii=D["report_radii"],
                 heat0=D.get("stored_heatmap", str(sd / f"{pref}_rank_heatmap_rank0.csv")),
                 starts=D.get("stored_starts", str(sd / f"{pref}_segment_starts.csv")),
                 births=D.get("stored_births", str(sd / f"{pref}_birth_summary.csv")),
                 edges=str(AUD / run / f"edges_stride{int(D.get('stride', 1))}.csv"),
                 window=D["e2"]["longest_lengths"], lengths=D["e2"]["segment_lengths"],
                 stored_maps=D.get("edge_maps", "literal,corrected"))
        for t in c["thresholds"]:
            if not any(abs(t - x) < 1e-15 for x in c["report_radii"]):
                raise SystemExit(f"{run}: threshold {t} not among the stored report radii")
    return cells


def cmd_plan() -> None:
    cells = load_cells()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "cells.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    # balance two lanes by the number of mapped pairs of the stored audit run
    size = {}
    for run in cells:
        s = json.loads((AUD / run / "T3" / "modes_summary.json").read_text())
        size[run] = s["n_edges_other"]
    order = sorted(cells, key=lambda k: -size[k])
    lanes = {"A": [], "B": []}
    load = {"A": 0, "B": 0}
    for run in order:
        ln = min(load, key=load.get)
        lanes[ln].append(run)
        load[ln] += size[run]
    out.write_text(json.dumps({"cells": cells, "lanes": lanes, "n_edges_other": size}, indent=1))
    print(f"{len(cells)} cells, {sum(len(c['thresholds']) for c in cells.values())} thresholds; lanes {load}")


def plan() -> dict:
    return json.loads((OUT / "cells.json").read_text())


def julia(script: Path, args: list[str], log: Path) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(script), *args],
                              stdout=fh, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed, see {log}")
    return time.time() - t0


def cmd_t3(run: str, field: int) -> None:
    c = plan()["cells"][run]
    for k in ("positions", "tangents", "heat0", "starts", "births", "edges"):
        if not Path(c[k]).exists():
            raise SystemExit(f"missing input {k}: {c[k]}")
    d = OUT / run
    out = d / f"F{field}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    d.mkdir(parents=True, exist_ok=True)
    args = ["--positions", c["positions"], "--tangents", c["tangents"], "--boxsize", str(c["boxsize"]),
            "--sb-radius", str(c["sb_radius"]), "--stride", str(c["stride"]), "--r-max", str(c["r_max"]),
            "--grid-heatmap", c["heat0"], "--report-radii", ",".join(repr(float(r)) for r in c["report_radii"]),
            "--starts", c["starts"], "--edges", c["edges"], "--stored-births", c["births"],
            "--modes", MODES, "--edge-maps", MAPS, "--field", str(field),
            "--package-check", "20", "--tri-samples", "300", "--tri-radii", ",".join(repr(t) for t in c["thresholds"]),
            "--out-dir", str(out), "--label", f"{run}_F{field}"]
    secs = julia(TOOLS / "signature_modes.jl", args, d / f"T3_F{field}.log")
    (d / f"T3_F{field}.time").write_text(f"{secs:.1f}\n")
    print(f"{run} F_{field}: {secs:.0f} s", flush=True)


def cmd_betti(run: str) -> None:
    c = plan()["cells"][run]
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    out = d / "beta1_Y_by_field.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    args = ["--positions", c["positions"], "--tangents", c["tangents"], "--boxsize", str(c["boxsize"]),
            "--sb-radius", str(c["sb_radius"]), "--stride", str(c["stride"]), "--r-max", str(c["r_max"]),
            "--fields", "2,3,43,1000003", "--out", str(out), "--label", run]
    secs = julia(TOOLS / "families/fu_prime_betti.jl", args, d / "beta1_Y_by_field.log")
    print(f"{run}: beta_1(Y) by field {secs:.0f} s", flush=True)


def cmd_indep(run: str, field: int) -> None:
    """independent_checks.jl (breadth-first forests, no union-find, no cha_common.jl, its own copy of the corrected
    map) against this run's T3 births (corrected map, modes curve and cloud) and the package's cycling_signature over
    the same field, on 30 random stored segments at the cell's thresholds."""
    c = plan()["cells"][run]
    d = OUT / run
    out = d / f"independent_check_F{field}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    radii = ",".join(repr(t) for t in c["thresholds"])
    args = ["--positions", c["positions"], "--tangents", c["tangents"], "--boxsize", str(c["boxsize"]),
            "--sb-radius", str(c["sb_radius"]), "--stride", str(c["stride"]), "--r-max", str(c["r_max"]),
            "--r-pkg", repr(max(c["thresholds"])), "--starts", c["starts"], "--edges", c["edges"],
            "--radii", radii, "--field", str(field), "--modes", MODES, "--edge-map", "corrected",
            "--t3-dir", str(d / f"F{field}"), "--t3-suffix", "_corrected", "--n-segments", "30", "--seed", "7",
            "--out", str(out)]
    secs = julia(TOOLS / "independent_checks.jl", args, d / f"independent_check_F{field}.log")
    print(f"{run} F_{field}: independent check {secs:.0f} s", flush=True)


def cmd_lane(phase: str, lane: str) -> None:
    P = plan()
    for run in P["lanes"][lane]:
        steps = ([("t3", 2)] if phase == "1" else [("t3", 43), ("t3", 3), ("betti", None)] if phase == "2"
                 else [("indep", 43)])
        for kind, f in steps:
            if kind == "indep":
                if (OUT / run / f"independent_check_F{f}.json").exists():
                    print(f"skip indep {run} F_{f}: done", flush=True)
                    continue
                cmd_indep(run, f)
            elif kind == "t3":
                if (OUT / run / f"F{f}" / "modes_summary.json").exists():
                    print(f"skip {run} F_{f}: done", flush=True)
                    continue
                cmd_t3(run, f)
            else:
                if (OUT / run / "beta1_Y_by_field.json").exists():
                    print(f"skip betti {run}: done", flush=True)
                    continue
                cmd_betti(run)
    print(f"lane {lane} phase {phase} finished", flush=True)


def counts(summary: dict, variant: str, r: float) -> dict | None:
    key = f"{variant}_r{r!r}"
    return summary["rank_counts_at_report_radii_by_length(rank0..max_rank)"].get(key)


def stored_package_counts(births_csv: str, r: float, max_rank: int) -> dict:
    per: dict = {}
    with open(births_csv) as fh:
        for row in csv.DictReader(fh):
            b = row["births"].strip().strip('"')
            bl = [float(x) for x in b.split(";")] if b else []
            per.setdefault(row["segment_length"], []).append(sum(1 for x in bl if x <= r))
    return {L: [sum(1 for k in ks if k == j) for j in range(max_rank + 1)] for L, ks in per.items()}


def cmd_validate() -> None:
    P = plan()
    res = {}
    all_ok = True
    for run, c in P["cells"].items():
        f = OUT / run / "F2" / "modes_summary.json"
        if not f.exists():
            res[run] = {"status": "missing"}
            all_ok = False
            continue
        mine = json.loads(f.read_text())
        st = json.loads((AUD / run / "T3" / "modes_summary.json").read_text())
        stc = AUD / f"{run}__corrected_map" / "T3" / "modes_summary.json"
        stc = json.loads(stc.read_text()) if stc.exists() else None
        cmp = []
        for v in ("curve_literal", "curve_corrected", "cloud_literal", "cloud_corrected"):
            for r in c["report_radii"]:
                a = counts(mine, v, r)
                src = "audit T3"
                b = counts(st, v, r)
                if b is None and stc is not None:
                    b, src = counts(stc, v, r), "audit T3 corrected-map follow-up"
                if b is None and v.endswith("_corrected") and st["n_edges_annotation_differs_between_maps"] == 0:
                    b = counts(st, v.replace("_corrected", "_literal"), r)
                    src = "audit T3 literal (0 edges with different annotation, so corrected = literal)"
                if b is None:
                    cmp.append({"variant": v, "r": r, "status": "no stored counts"})
                    continue
                ok = a == b
                all_ok &= ok
                cmp.append({"variant": v, "r": r, "source": src, "equal": ok,
                            "n_lengths": len(a) if a else 0})
        # package (stored births) at thresholds within the stored r_max, curve_literal
        pk = []
        mr = mine["beta1_Y"] if mine["beta1_Y"] > 0 else 1
        for r in c["report_radii"]:
            if r <= c["r_max"] + 1e-15:
                a = counts(mine, "curve_literal", r)
                b = stored_package_counts(c["births"], r, max(mr, 1))
                pk.append({"r": r, "curve_literal_equals_package": a == b})
        val = mine.get("validation", {})
        res[run] = {"comparisons": cmp, "package_counts": pk,
                    "beta1_Y": [mine["beta1_Y"], st["beta1_Y"]],
                    "n_edges_annotation_differs": [mine["n_edges_annotation_differs_between_maps"],
                                                   st["n_edges_annotation_differs_between_maps"]],
                    "heatmap_files": val.get("curve_vs_stored_heatmap_files"),
                    "stored_heatmap_files_audit": st.get("validation", {}).get("curve_vs_stored_heatmap_files"),
                    "package_direct": {k: v for k, v in val.get("package_direct", {}).items() if k != "rows"},
                    "package_direct_audit": {k: v for k, v in st.get("validation", {}).get("package_direct", {}).items() if k != "rows"}}
    n_eq = sum(1 for r in res.values() for x in r.get("comparisons", []) if x.get("equal") is True)
    n_ne = sum(1 for r in res.values() for x in r.get("comparisons", []) if x.get("equal") is False)
    n_na = sum(1 for r in res.values() for x in r.get("comparisons", []) if "equal" not in x)
    out = {"all_equal": all_ok, "n_equal": n_eq, "n_different": n_ne, "n_without_stored": n_na, "cells": res}
    (OUT / "validation_F2.json").write_text(json.dumps(out, indent=1))
    print(f"F_2 validation: {n_eq} equal, {n_ne} different, {n_na} without stored counts; all equal: {all_ok}")
    for run, r in res.items():
        bad = [x for x in r.get("comparisons", []) if x.get("equal") is False]
        if bad or r.get("status"):
            print(run, r.get("status"), bad[:4])


def window_stats(cnt: dict, window) -> tuple:
    lo, hi = window
    win = [L for L in cnt if lo <= int(L) <= hi]
    F = min(cnt[L][1] / sum(cnt[L]) for L in win)
    G = min(sum(cnt[L][1:]) / sum(cnt[L]) for L in win)
    O = next((int(L) for L in sorted(cnt, key=int) if cnt[L][1] >= 0.95 * sum(cnt[L])), None)
    mx = max(max((k for k, n in enumerate(cnt[L]) if n > 0), default=0) for L in win)
    return F, O, G, mx


def fmt(s: tuple) -> str:
    F, O, G, mx = s
    g = lambda x: "1" if x == 1 else ("0" if x == 0 else f"{x:.3g}")
    extra = f" (rank >= 1: {g(G)}; rank <= {mx})" if mx > 1 else ""
    return f"{g(F)} / {O if O is not None else 'none'}{extra}"


def cmd_summarize() -> None:
    P = plan()
    rows = []
    for run, c in P["cells"].items():
        S = {f: json.loads((OUT / run / f"F{f}" / "modes_summary.json").read_text()) for f in FIELDS}
        bf = OUT / run / "beta1_Y_by_field.json"
        B = json.loads(bf.read_text()) if bf.exists() else None
        for t in c["thresholds"]:
            row = {"run": run, "t": t, "offset_r": t / 2, "h": c["h"], "offset_bound": c["h"] / 2,
                   "category": c["class"][next(k for k in c["class"] if abs(float(k) - t) < 1e-15)].split(":")[0],
                   "window": c["window"]}
            for f in FIELDS:
                row[f"beta1_Y_F{f}"] = B["fields"][f"F_{f}"]["beta_1_Y"] if B else None
                row[f"annotation_faithful_F{f}"] = B["fields"][f"F_{f}"]["annotation_faithful"] if B else None
            row["beta1_Y_Q_proxy"] = B["fields"]["F_1000003"]["beta_1_Y"] if B else None
            row["beta1_Y_package"] = S[2]["beta1_Y"]
            for mode in ("curve", "cloud"):
                for mp in ("corrected", "literal"):
                    v = f"{mode}_{mp}"
                    cs = {f: counts(S[f], v, t) for f in FIELDS}
                    for f in FIELDS:
                        row[f"{v}_F{f}"] = fmt(window_stats(cs[f], c["window"]))
                    diffs = sorted(int(L) for L in cs[2] if not (cs[2][L] == cs[3][L] == cs[43][L]))
                    row[f"{v}_lengths_differing"] = ";".join(map(str, diffs))
                    row[f"{v}_counts"] = {f: cs[f] for f in FIELDS}
            rows.append(row)
    keys = [k for k in rows[0] if not k.endswith("_counts")]
    with open(OUT / "summary_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary_counts.json").write_text(json.dumps(rows, indent=1))
    n_diff = sum(1 for r in rows for v in ("curve_corrected", "cloud_corrected", "curve_literal", "cloud_literal")
                 if r[f"{v}_lengths_differing"])
    print(f"{len(rows)} (cell, threshold) rows; variant rows with a count that differs between fields: {n_diff}")
    for r in rows:
        print(r["run"], r["t"], [r[f"beta1_Y_F{f}"] for f in FIELDS], r["curve_corrected_F43"], r["cloud_corrected_F43"],
              "diff:", r["curve_corrected_lengths_differing"] or "-", r["cloud_corrected_lengths_differing"] or "-",
              r["curve_literal_lengths_differing"] or "-", r["cloud_literal_lengths_differing"] or "-")


def cmd_table() -> None:
    """Markdown table for the E2 note (summary.md) from summary_rows.csv, cells.json and the independent checks."""
    P = plan()
    rows = list(csv.DictReader(open(OUT / "summary_rows.csv")))
    L = ["| system | arm, cell | boxsize = C | t | r = t/2 | h/2 | t <= boxsize | category | beta_1(Y) over F_2, F_3, F_43 (rational proxy) | "
         "curve F / O over F_43 (F_2) | cloud F / O over F_43 (F_2) | lengths with a count that differs between F_2, F_3, F_43 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = P["cells"][r["run"]]
        sysname, arm, cell = r["run"].split("__")[:3]
        t = float(r["t"])
        diffs = [r[f"{v}_lengths_differing"] for v in ("curve_corrected", "cloud_corrected", "curve_literal", "cloud_literal")]
        lit = ""
        if r["curve_literal_F43"] != r["curve_corrected_F43"] or r["cloud_literal_F43"] != r["cloud_corrected_F43"]:
            lit = f" (literal map: curve {r['curve_literal_F43']}, cloud {r['cloud_literal_F43']}, the same over all three fields)"
        L.append(f"| {'rimless wheel' if sysname == 'rimless' else 'compass, phi = 0.07'} | {arm.replace('_', ' ')}, {cell.replace('_', ' ')} | "
                 f"{c['boxsize']} | {t:.4g} | {t / 2:.4g} | {float(r['offset_bound']):.5g} | {'yes' if t <= c['boxsize'] + 1e-12 else 'no'} | (a) | "
                 f"{r['beta1_Y_F2']}, {r['beta1_Y_F3']}, {r['beta1_Y_F43']} ({r['beta1_Y_Q_proxy']}) | "
                 f"{r['curve_corrected_F43']} ({r['curve_corrected_F2']}) | {r['cloud_corrected_F43']} ({r['cloud_corrected_F2']}){lit} | "
                 f"{'none' if not any(diffs) else '; '.join(d for d in diffs if d)} |")
    ind = []
    for run in P["cells"]:
        f = OUT / run / "independent_check_F43.json"
        if f.exists():
            s = json.loads(f.read_text())
            ind.append((run, s["comparisons"], s["differing"]))
    (OUT / "summary.md").write_text("\n".join(L) + "\n\nIndependent checks over F_43 (corrected map, 30 segments per cell):\n\n" +
                                    "\n".join(f"- {r}: comparisons {c}, differing {d}" for r, c, d in ind) + "\n")
    print("\n".join(L))
    print(f"independent checks: {len(ind)} cells; with a difference: {[r for r, c, d in ind if d]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["table"]:
        cmd_table()
        sys.exit(0)
    a = sys.argv[1:]
    if a[:1] == ["plan"]:
        cmd_plan()
    elif a[:1] == ["t3"]:
        cmd_t3(a[1], int(a[2]))
    elif a[:1] == ["betti"]:
        cmd_betti(a[1])
    elif a[:1] == ["indep"]:
        cmd_indep(a[1], int(a[2]))
    elif a[:1] == ["lane"]:
        cmd_lane(a[1], a[2])
    elif a[:1] == ["validate"]:
        cmd_validate()
    elif a[:1] == ["summarize"]:
        cmd_summarize()
    else:
        raise SystemExit(__doc__)
