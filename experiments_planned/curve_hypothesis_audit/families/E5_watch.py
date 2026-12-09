#!/usr/bin/env python3
"""Watcher of the curve hypothesis audit of E5 and E5b: one scan and audit cycle per call.

    python E5_watch.py --once          scan the three output roots, audit every complete signature run
                                       not yet audited (one at a time), rewrite index.csv and SUMMARY.md;
                                       exit 3 when no unfinished stage is left, 0 otherwise
    python E5_watch.py --list          print the discovered signature runs and their state
    python E5_watch.py --summary-only  rewrite index.csv and SUMMARY.md from the status files

E5_watch.sh calls --once every few minutes for at most 48 hours. A root is finished when its
driver wrote its outcomes file, or when its driver's tmux session has been absent for two hours
without one (then no stage of it can finish). Before each audit the watcher waits for at least
3 GB of available memory (it skips the run in this cycle otherwise). A failed audit is retried
once in a later cycle. Testing options (--roots-json, --audit-root, --test-*) write elsewhere.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import E5_audit_lib as lib  # noqa: E402

ABSENT_HOURS = 2.0


def session_alive(name: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True).returncode == 0


def root_states(roots, audit_root: Path) -> dict:
    state_path = audit_root / "_watch_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    out = {}
    for R in roots:
        root = Path(R["root"])
        plan = (root / R["plan"]).exists()
        outcomes = (root / R["outcomes"]).exists()
        alive = session_alive(R["session"]) if R.get("session") else False
        key = R["name"]
        if outcomes:
            finished, why = True, "driver wrote its outcomes file"
        elif alive:
            state.pop(key, None)
            finished, why = False, f"tmux session {R['session']} running (queue or driver), no outcomes file yet"
        else:
            first = state.setdefault(key, {"session_absent_since": time.time()})["session_absent_since"]
            hours = (time.time() - first) / 3600
            finished = hours >= ABSENT_HOURS
            why = f"driver session {R.get('session')} absent for {hours:.2f} h, no outcomes file"
        out[key] = {"root": str(root), "plan": plan, "outcomes": outcomes, "session_alive": alive, "finished": finished, "why": why}
    lib.guard_output(state_path, audit_root)
    state_path.write_text(json.dumps(state, indent=2))
    return out


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def g(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{nd}g}"


def head(h: dict | None) -> str:
    if not h:
        return "n/a"
    o = h["rank1_onset_95pct"]
    return f"{'none' if o is None else o} / {g(h['final_rank1_fraction'], 3)}"


def cls_cell(cm: dict, cls: str) -> str:
    c = cm.get(cls)
    if c is None:
        return "none"
    return f"{g(c['d_C_max'])} (pos {g(c['position_max'])}, dir {g(c['direction_max'])})"


def write_outputs(runs: list[dict], states: dict, audit_root: Path) -> None:
    statuses = []
    for st_path in sorted(audit_root.glob("*/*/seed_*/status.json")):
        try:
            statuses.append(json.loads(st_path.read_text()))
        except json.JSONDecodeError:
            continue
    order = lambda s: (0 if s["run"]["family"] == "E5" else 1, s["run"]["lane"], lib.EXPERIMENT_ORDER.get(s["run"]["experiment"], 9), s["run"]["seed"])
    statuses.sort(key=order)

    # index CSV: one row per audited run and radius
    rows = []
    for s in statuses:
        r = s["run"]
        res = s.get("results") or {}
        base = {"family": r["family"], "lane": r["lane"], "experiment": r["experiment"], "seed": r["seed"],
                "status": s["status"], "attempts": s.get("attempts"), "finished": s.get("finished"), "audit_dir": r["out_dir"],
                "n_samples": res.get("n_samples"), "dim": res.get("dim"), "stride": res.get("stride"), "boxsize": res.get("boxsize"),
                "sb_radius": res.get("sb_radius"), "C": res.get("C"), "beta1_Y": res.get("beta1_Y_stored"),
                "bound_max_consecutive_d_C": res.get("bound"), "n_consecutive_pairs": res.get("n_consecutive_pairs"),
                "smallest_stored_radius_above_bound": res.get("smallest_stored_radius_above_bound"),
                "t3_variant": s.get("t3_variant"), "classification": (res.get("classification") or {}).get("class"),
                "error": s.get("error", "")}
        for e in res.get("per_radius", []) or [{}]:
            row = dict(base)
            row.update({"radius": e.get("radius"), "radius_kind": e.get("kind"), "package_violations": e.get("package_violations"),
                        "below_bound": e.get("below_bound"),
                        "classification": base["classification"] if e.get("kind", "reported") == "reported" else "",
                        "stored_onset_final": head(e.get("stored")) if e else "",
                        "split_literal_onset_final": head((e.get("modes") or {}).get("split_literal")) if e else "",
                        "cloud_literal_onset_final": head((e.get("modes") or {}).get("cloud_literal")) if e else ""})
            rows.append(row)
    idx = audit_root / "index.csv"
    lib.guard_output(idx, audit_root)
    fields = ["family", "lane", "experiment", "seed", "status", "attempts", "finished", "radius", "radius_kind", "n_samples", "dim",
              "stride", "boxsize", "sb_radius", "C", "beta1_Y", "package_violations", "n_consecutive_pairs", "bound_max_consecutive_d_C",
              "below_bound", "smallest_stored_radius_above_bound", "t3_variant", "stored_onset_final", "split_literal_onset_final",
              "cloud_literal_onset_final", "classification", "audit_dir", "error"]
    with open(idx, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # SUMMARY.md
    L = []
    L.append("# Curve hypothesis audit of E5 and E5b")
    L.append("")
    L.append(f"Written by `curve_hypothesis_audit/families/E5_watch.py` at {lib.now()}. Every number below is read from the output files of the run's audit folder (`status.json` collects them). The tables audit each signature run on its own; they are not a comparison between runs, lanes or E5 and E5b, and none is made here.")
    L.append("")
    L.append("Conventions. The radius r of a stored table bounds only the closing edge (i, j) of the package's cycles; the consecutive edges are used at every radius. The bound is the largest consecutive distance d_C(p_k, p_k+1) of the lift (the package's `max_consecutive_distance`, C = boxsize * sb_radius). Violations at r are the package's `curve_hypothesis_violations` (number of consecutive pairs with d_C >= r). A radius is BELOW THE BOUND when r <= bound. Modes (T3): `curve` reimplements the package and is validated against the stored births; `split` gives free only the flow and cylinder consecutive edges, so no edge across a seam or reset enters before its length; `cloud` gives no edge for free (Rips graph). Literal and corrected are the package's edge map and the same with the positions divided by boxsize in the branch of endpoint box distance >= 2. Headline numbers are those of the E5 summary: the first segment length whose rank-1 fraction is >= 0.95 (onset) and the rank-1 fraction at the longest length (final), written onset / final. Classification at the reported radius: (a) above the bound; flagged (b): below the bound but the headline is reproduced by split or cloud with the literal map; flagged (c): below the bound and reproduced by neither, so it depends on bridged consecutive edges.")
    L.append("")
    L.append("## Roots")
    L.append("")
    L.append("| root | plan | driver | signature runs complete | audited (done) | failed | not yet complete |")
    L.append("|---|---|---|---|---|---|---|")
    by_root = {}
    for r in runs:
        by_root.setdefault(r["root_name"], []).append(r)
    done_keys = {(s["run"]["lane"], s["run"]["experiment"], s["run"]["seed"]): s for s in statuses}
    for name, st in states.items():
        rr = by_root.get(name, [])
        comp = [r for r in rr if r["complete"]]
        dn = [r for r in comp if done_keys.get((r["lane"], r["experiment"], r["seed"]), {}).get("status") == "done"]
        fl = [r for r in comp if done_keys.get((r["lane"], r["experiment"], r["seed"]), {}).get("status") == "failed"]
        nc = len(rr) - len(comp)
        ncc = f"{nc} (root finished: these stages failed or were skipped and will not complete)" if st["finished"] and nc else str(nc)
        L.append(f"| `{Path(st['root']).name}` | {'yes' if st['plan'] else 'not written yet'} | {st['why']} | {len(comp)} of {len(rr)} | {len(dn)} | {len(fl)} | {ncc} |")
    L.append("")
    if not statuses:
        L.append("No signature run of E5 or E5b was complete when this file was written, so nothing has been audited yet.")
        L.append("")
    for fam in ("E5", "E5b"):
        S = [s for s in statuses if s["run"]["family"] == fam]
        if not S:
            continue
        L.append(f"## {fam}")
        L.append("")
        ok = [s for s in S if s["status"] == "done"]
        bad = [s for s in S if s["status"] != "done"]
        if ok:
            L.append("### Lift, bound and package violations at the reported radius")
            L.append("")
            L.append("| lane | experiment | seed | samples, dim, stride | boxsize | sb_radius | C | beta1(Y) | reported r | violations (of consecutive pairs) | bound | flag |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for s in ok:
                r, res = s["run"], s["results"]
                e = res["per_radius"][0]
                flag = "BELOW THE BOUND" if e["below_bound"] else "above the bound"
                L.append(f"| {r['lane']} | {r['experiment']} | {r['seed']} | {res['n_samples']}, {res['dim']}, {res['stride']} | {g(res['boxsize'])} | {g(res['sb_radius'])} | {g(res['C'])} | {res['beta1_Y_stored']} | {g(e['radius'])} | {e.get('package_violations')} of {res['n_consecutive_pairs']} | {g(res['bound'])} | {flag} |")
            L.append("")
            L.append("### Largest consecutive d_C by edge class (with the largest position part and the largest C times direction part in the class)")
            L.append("")
            L.append("| lane | experiment | seed | all edges | flow | cylinder | seam arc to cylinder | seam cylinder to arc (gluing) | jump | other |")
            L.append("|---|---|---|---|---|---|---|---|---|---|")
            for s in ok:
                r, cm = s["run"], s["results"]["class_maxima"]
                L.append(f"| {r['lane']} | {r['experiment']} | {r['seed']} | {cls_cell(cm, 'all')} | {cls_cell(cm, 'flow')} | {cls_cell(cm, 'cylinder')} | {cls_cell(cm, 'seam_arc_to_cyl')} | {cls_cell(cm, 'seam_cyl_to_arc')} | {cls_cell(cm, 'jump')} | {cls_cell(cm, 'other')} |")
            L.append("")
            L.append("### Stored subsegments with a violating pair, and radii above the bound")
            L.append("")
            L.append("| lane | experiment | seed | reported r | stored subsegments with a violating pair (min, max over lengths) | smallest stored radius above the bound | first audited radius above the bound |")
            L.append("|---|---|---|---|---|---|---|")
            for s in ok:
                r, res = s["run"], s["results"]
                e = res["per_radius"][0]
                a = e.get("segments_affected")
                ac = "n/a" if a is None else f"{a['n_affected']} of {a['n_segments']} ({g(a['fraction_min_over_lengths'], 3)}, {g(a['fraction_max_over_lengths'], 3)})"
                fa = res.get("first_radius_above_bound")
                fac = "none" if fa is None else f"{g(fa['radius'])} ({'stored grid' if fa['grid'] == 'stored' else 'audit ext grid, beyond the stored grid'})"
                L.append(f"| {r['lane']} | {r['experiment']} | {r['seed']} | {g(e['radius'])} | {ac} | {g(res['smallest_stored_radius_above_bound'])} | {fac} |")
            L.append("")
            for kind, title in (("reported", "Rank-1 headline at the reported radius (onset / final)"),
                                ("first_above_bound", "Rank-1 headline at the first audited radius above the bound (onset / final)")):
                L.append(f"### {title}")
                L.append("")
                L.append("| lane | experiment | seed | r | stored run | curve literal | split literal | split corrected | cloud literal | cloud corrected |" + (" classification |" if kind == "reported" else ""))
                L.append("|---|---|---|---|---|---|---|---|---|---|" + ("---|" if kind == "reported" else ""))
                for s in ok:
                    r, res = s["run"], s["results"]
                    e = next((x for x in res["per_radius"] if x["kind"] == kind), None)
                    if e is None:
                        L.append(f"| {r['lane']} | {r['experiment']} | {r['seed']} | none | | | | | | |" + (" |" if kind == "reported" else ""))
                        continue
                    m = e.get("modes", {})
                    stored = head(e.get("stored")) if e.get("stored") else "not stored (radius beyond the stored grid)"
                    row = f"| {r['lane']} | {r['experiment']} | {r['seed']} | {g(e['radius'])} | {stored} | {head(m.get('curve_literal'))} | {head(m.get('split_literal'))} | {head(m.get('split_corrected'))} | {head(m.get('cloud_literal'))} | {head(m.get('cloud_corrected'))} |"
                    if kind == "reported":
                        row += f" {res['classification']['text']} |"
                    L.append(row)
                L.append("")
            L.append("### Validation of each audit")
            L.append("")
            L.append("| lane | experiment | seed | ground truth | T3 variant, pairs mapped | curve literal vs stored births | curve literal vs stored heatmap files | package rerun | independent check | pairs whose annotation differs between the maps |")
            L.append("|---|---|---|---|---|---|---|---|---|---|")
            for s in ok:
                r, res = s["run"], s["results"]
                gt = s.get("ground_truth", {})
                if gt.get("type") == "chyll-tags":
                    tj = Path(r["out_dir"]) / "audit" / "tags.json"
                    t = json.loads(tj.read_text()) if tj.exists() else {}
                    gtc = f"exporter rerun, re-encoded max deviation {g(t.get('max_abs_dev_reencoded_vs_stored'))}"
                else:
                    rep = gt.get("report", {})
                    gtc = f"stream rebuilt, piece kinds equal: {g(rep.get('piece_kind_equal'))}, re-encoded max deviation {g(rep.get('max_abs_dev_reencoded_vs_stored_positions'))}"
                v = res.get("validation") or {}
                cb = v.get("curve_vs_stored_births")
                cbc = "n/a" if not cb else f"{cb['n_identical_births']} of {cb['n_segments']} identical"
                hf = v.get("curve_vs_stored_heatmap_files") or {}
                hfc = "n/a" if not hf else "; ".join(f"{k}: {x['differing']} of {x['cells']} differ" for k, x in sorted(hf.items()))
                pk = v.get("package_direct")
                pkc = "n/a" if not pk else f"{pk['n_package_equals_stored']} of {pk['n_checked']} equal stored, {pk['n_package_equals_curve_mode']} equal curve"
                ic = res.get("independent_check")
                icc = "not run" if not ic else f"{sum((ic.get('comparisons') or {}).values())} comparisons, differing {ic.get('differing') or 0}"
                var = s.get("t3_variant")
                L.append(f"| {r['lane']} | {r['experiment']} | {r['seed']} | {gtc} | {'tool signature_modes.jl' if var == 'tool' else ('windowed copy E5_signature_modes_window.jl' if var == 'window' else 'not run')}, {res.get('n_edges_mapped', 'n/a')} | {cbc} | {hfc} | {pkc} | {icc} | {res.get('n_edges_annotation_differs_between_maps', 'n/a')} |")
            L.append("")
            notes = [(s["run"], n) for s in ok for n in s.get("notes", [])]
            if notes:
                L.append("Notes:")
                L.append("")
                for r, n in notes:
                    L.append(f"- {r['lane']} {r['experiment']} seed {r['seed']}: {n}")
                L.append("")
        if bad:
            L.append("### Audits not completed")
            L.append("")
            for s in bad:
                r = s["run"]
                L.append(f"- {r['lane']} {r['experiment']} seed {r['seed']}: status {s['status']}, attempt {s.get('attempts')}, {s.get('error', '')}")
            L.append("")
    summ = audit_root / "SUMMARY.md"
    lib.guard_output(summ, audit_root)
    summ.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--roots-json", default=None, help="testing: JSON list of roots replacing the three output roots")
    ap.add_argument("--audit-root", default=None, help="testing: audit output root")
    ap.add_argument("--only", default=None, help="audit only runs whose lane/experiment/seed_XXX contains this text")
    ap.add_argument("--test-max-runs", type=int, default=None)
    ap.add_argument("--test-lengths", default=None)
    ap.add_argument("--skip-independent", action="store_true")
    a = ap.parse_args()
    roots = lib.ROOTS if a.roots_json is None else json.loads(Path(a.roots_json).read_text())
    audit_root = lib.AUDIT_ROOT if a.audit_root is None else Path(a.audit_root)
    audit_root.mkdir(parents=True, exist_ok=True)
    test = {}
    if a.test_max_runs:
        test["max_runs"] = a.test_max_runs
    if a.test_lengths:
        test["lengths"] = a.test_lengths
    if a.skip_independent:
        test["skip_independent"] = True

    runs = lib.discover(roots, audit_root)
    if a.list:
        for r in runs:
            st = lib.read_status(r)
            print(f"{r['lane']:28s} {r['experiment']:9s} seed {r['seed']:3d} complete={r['complete']!s:5s} audit={None if st is None else st.get('status')}  {r['marker']}")
        return 0
    states = root_states(roots, audit_root)
    if a.summary_only:
        write_outputs(runs, states, audit_root)
        return 0
    if not a.once:
        ap.error("give --once, --list or --summary-only")

    todo = [r for r in runs if lib.needs_audit(r)]
    if a.only:
        todo = [r for r in todo if a.only in f"{r['lane']}/{r['experiment']}/seed_{r['seed']:03d}"]
    lib.log(f"{len(runs)} signature runs in the plans, {sum(r['complete'] for r in runs)} complete, {len(todo)} to audit; roots: "
            + "; ".join(f"{k}: {v['why']}" for k, v in states.items()))
    write_outputs(runs, states, audit_root)
    for r in todo:
        mem = lib.mem_available_gb()
        if mem < lib.MEM_MIN_GB:
            lib.log(f"only {mem:.1f} GB available (< {lib.MEM_MIN_GB}); {r['lane']} {r['experiment']} seed {r['seed']} waits for the next cycle")
            break
        lib.log(f"audit {r['lane']} {r['experiment']} seed {r['seed']} ({mem:.1f} GB available) -> {r['out_dir']}")
        t0 = time.time()
        st = lib.audit_run(r, audit_root, test)
        cls = ((st.get("results") or {}).get("classification") or {}).get("text", "")
        lib.log(f"  {st['status']} in {(time.time() - t0) / 60:.1f} min {st.get('error', '')} {cls}")
        write_outputs(lib.discover(roots, audit_root), root_states(roots, audit_root), audit_root)

    runs = lib.discover(roots, audit_root)
    states = root_states(roots, audit_root)
    write_outputs(runs, states, audit_root)
    pending_audits = [r for r in runs if lib.needs_audit(r)]
    if all(v["finished"] for v in states.values()) and not pending_audits:
        lib.log("no unfinished stage and no pending audit is left")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
