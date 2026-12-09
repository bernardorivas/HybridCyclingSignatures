#!/usr/bin/env python3
"""Follow-up of the curve hypothesis audit, archived family: the 54 run-radius rows that the audit flagged
and did not decide in modes split and cloud.

Runs, in order of importance: Example 3 latent compass runs (coarse dt 0.02, then fine dt 0.005), the raw
compass period-2 control and the bouncing-ball plateau run with vector-field directions, Roessler periods
2, 4, 8 and chaos. For each run it calls the windowed copy of T3 (families/E5_signature_modes_window.jl,
used unmodified) with the parameters of the stored run: modes curve, split and cloud, literal and corrected
edge map, on every stored subsegment, with the stored radius grid and the reported radii. The window W is
the largest stored segment length, so that every birth of every stored subsegment is unchanged (see the
header of E5_signature_modes_window.jl).

    followup_archived_undecided.py plan                 pair counts, memory estimates -> OUT/plan.json
    followup_archived_undecided.py worker --name a      claim runs in priority order and run them, one Julia
                                                        process at a time per worker (start at most two workers)
    followup_archived_undecided.py summarize            OUT/summary_table.csv and OUT/SUMMARY.md

All outputs go into OUT = curve_hypothesis_audit_2026-11-18/followup_2026-11-18/archived_undecided/, one new
folder per run (an existing non-empty folder is never reused). Inputs are read only: the descriptors, edge
class files and T1 summaries of the archived family, the stored run files under period_doubling/ and
chyll_v2/cycling_signature/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
TOOLS = CODE / "experiments_planned" / "curve_hypothesis_audit"
WINDOW_T3 = TOOLS / "families" / "E5_signature_modes_window.jl"
AUDIT = CODE / "experiments_planned" / "outputs" / "curve_hypothesis_audit_2026-11-18"
ARCH = AUDIT / "archived"
OUT = AUDIT / "followup_2026-11-18" / "archived_undecided"
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = CODE / "period_doubling" / "julia"
MEM_MIN_GB = 3.0

# priority order: Example 3 coarse, Example 3 fine, controls, Roessler
REGIMES = ["period1", "period2", "period4", "period8", "chaos"]
LABELS = (
    [f"archived_pd_latent_compass_{r}" for r in REGIMES]
    + [f"archived_pd_fine_latent_compass_{r}" for r in REGIMES]
    + ["archived_pd_raw_compass_period2", "archived_bb_phaseB_long_plateau_vfield"]
    + [f"archived_pd_roessler_{r}" for r in ["period2", "period4", "period8", "chaos"]]
)
VARIANTS = ["curve_literal", "curve_corrected", "split_literal", "split_corrected", "cloud_literal", "cloud_corrected"]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for ln in fh:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1048576
    return 0.0


def guard(path: Path) -> None:
    p = path.resolve()
    if p != OUT.resolve() and OUT.resolve() not in p.parents:
        raise RuntimeError(f"refusing to write outside {OUT}: {p}")


def parse_metadata(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_descriptor(label: str) -> dict:
    D = json.loads((ARCH / label / "descriptor.json").read_text())
    D["metadata"] = parse_metadata(Path(D["stored_dir"]) / f"{D['stored_prefix']}_metadata.txt")
    D["lengths"] = [int(x) for x in D["metadata"]["segment_lengths"].split(",")]
    D["window"] = max(D["lengths"])
    D["edges_file"] = str(ARCH / label / f"edges_stride{D['stride']}.csv")
    return D


def count_window_pairs(D: dict, block: int = 256) -> tuple[int, int]:
    """Number of non-consecutive pairs (i, j), j >= i + 2, j - i <= W - 1 with d_C <= r_max (after the
    stride), and the number of samples."""
    X = np.loadtxt(D["positions"])[:: D["stride"]]
    T = np.loadtxt(D["tangents"])[:: D["stride"]]
    if X.ndim == 1:
        X, T = X[:, None], T[:, None]
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    C = D["boxsize"] * D["sb_radius"]
    W, r = D["window"], D["r_max"]
    N = len(X)
    total = 0
    for a in range(0, N, block):
        b = min(N, a + block)
        lo = a + 2
        hi = min(N, b + W - 1)
        if lo >= hi:
            continue
        xa, xb = X[a:b], X[lo:hi]
        ta, tb = T[a:b], T[lo:hi]
        dp = np.sqrt(np.maximum((xa ** 2).sum(1)[:, None] + (xb ** 2).sum(1)[None, :] - 2 * xa @ xb.T, 0))
        du = C * np.sqrt(np.maximum((ta ** 2).sum(1)[:, None] + (tb ** 2).sum(1)[None, :] - 2 * ta @ tb.T, 0))
        Dm = np.maximum(dp, du)
        I = np.arange(a, b)[:, None]
        J = np.arange(lo, hi)[None, :]
        m = (J >= I + 2) & (J - I <= W - 1) & (Dm <= r)
        total += int(m.sum())
    return total, N


def est_mem_gb(pairs: int, N: int, beta: int) -> float:
    return 1.5 + (pairs + N) * (300 + 16 * max(beta, 1)) / 1e9


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def cmd_plan(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = []
    for lab in LABELS:
        D = load_descriptor(lab)
        t0 = time.time()
        pairs, N = count_window_pairs(D)
        beta = int(D["metadata"]["beta1_Y"])
        rec = {"label": lab, "N_post_stride": N, "stride": D["stride"], "boxsize": D["boxsize"], "sb_radius": D["sb_radius"],
               "r_max": D["r_max"], "report_radii": D["report_radii"], "window": D["window"], "n_lengths": len(D["lengths"]),
               "n_runs": int(D["metadata"]["n_runs"]), "beta1_Y": beta, "window_pairs": pairs,
               "est_mem_gb": round(est_mem_gb(pairs, N, beta), 2)}
        plan.append(rec)
        log(f"{lab}: N={N} W={D['window']} beta1={beta} window pairs {pairs} est mem {rec['est_mem_gb']} GB ({time.time() - t0:.0f} s)")
    p = OUT / "plan.json"
    if p.exists():
        p = OUT / f"plan_{datetime.now().strftime('%H%M%S')}.json"
    guard(p)
    p.write_text(json.dumps(plan, indent=2))
    return 0


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------

def t3_args(D: dict, t3_dir: Path, label: str) -> list[str]:
    sd, pre = Path(D["stored_dir"]), D["stored_prefix"]
    sbr = D["sb_radius"]
    sbr = int(sbr) if float(sbr).is_integer() else sbr
    return ["--positions", D["positions"], "--tangents", D["tangents"], "--boxsize", str(D["boxsize"]),
            "--sb-radius", str(sbr), "--stride", str(D["stride"]), "--r-max", str(D["r_max"]),
            "--grid-heatmap", str(sd / f"{pre}_rank_heatmap_rank0.csv"),
            "--report-radii", ",".join(str(r) for r in D["report_radii"]),
            "--starts", str(sd / f"{pre}_segment_starts.csv"), "--edges", D["edges_file"],
            "--stored-births", str(sd / f"{pre}_birth_summary.csv"),
            "--modes", "curve,split,cloud", "--edge-maps", "literal,corrected", "--field", str(D.get("field", 2)),
            "--package-check", "20", "--tri-samples", "1000", "--window", str(D["window"]),
            "--out-dir", str(t3_dir), "--label", label]


def claim(label: str) -> bool:
    d = OUT / "_claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(d / label)
        return True
    except FileExistsError:
        return False


def cmd_worker(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {r["label"]: r for r in json.loads((OUT / "plan.json").read_text())}
    log(f"worker {a.name} started")
    for lab in LABELS:
        if a.only and lab not in a.only:
            continue
        if not claim(lab):
            continue
        D = load_descriptor(lab)
        run_dir = OUT / lab
        guard(run_dir)
        if run_dir.exists() and any(run_dir.iterdir()):
            log(f"{lab}: folder exists and is not empty, skipped")
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        need = plan[lab]["est_mem_gb"] + MEM_MIN_GB
        while mem_available_gb() < need:
            log(f"{lab}: waiting for memory ({mem_available_gb():.1f} GB available, need {need:.1f})")
            time.sleep(30)
        t3_dir = run_dir / "T3_window"
        args = t3_args(D, t3_dir, lab)
        (run_dir / "args.json").write_text(json.dumps({"script": str(WINDOW_T3), "args": args, "plan": plan[lab]}, indent=2))
        env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        status = {"label": lab, "worker": a.name, "started": now(), "plan": plan[lab]}
        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
        log(f"{lab}: start ({mem_available_gb():.1f} GB available)")
        t0 = time.time()
        with open(run_dir / "T3_window.log", "w") as fh:
            rc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(WINDOW_T3), *args], stdout=fh,
                                stderr=subprocess.STDOUT, env=env, cwd=str(run_dir)).returncode
        status.update({"returncode": rc, "finished": now(), "seconds": round(time.time() - t0, 1),
                       "status": "done" if rc == 0 and (t3_dir / "modes_summary.json").exists() else "failed"})
        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
        log(f"{lab}: {status['status']} in {status['seconds']} s")
    log(f"worker {a.name} finished")
    return 0


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------

def read_rank_at_radius(path: Path) -> dict:
    """{radius: {length: (n_segments, rank0)}} of a T3 rank_at_radius file."""
    out: dict = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            out.setdefault(float(row["radius"]), {})[int(row["segment_length"])] = (int(row["n_segments"]), int(row["rank0"]))
    return out


def read_heatmap(path: Path) -> tuple[list[int], dict[float, list[int]]]:
    with open(path) as fh:
        rows = list(csv.reader(fh))
    return [int(x) for x in rows[0][1:]], {float(r[0]): [int(float(x)) for x in r[1:]] for r in rows[1:] if r}


def at(d: dict, r: float):
    for k, v in d.items():
        if abs(k - r) < 1e-9:
            return v
    return None


def stored_at_radius(D: dict, r: float, nseg: dict[int, int]) -> dict[int, int] | None:
    """Stored number of segments with rank >= 1 per length at the reported radius, n - rank0, from the stored
    rank_at_radius file; None if the file is missing."""
    tag = ("%g" % r).replace(".", "p")
    f = Path(D["stored_dir"]) / f"{D['stored_prefix']}_rank_at_radius_r{tag}.csv"
    if not f.exists():
        return None
    out = {}
    with open(f) as fh:
        for row in csv.DictReader(fh):
            out[int(row["segment_length"])] = nseg[int(row["segment_length"])] - int(row["rank0"])
    return out


def stored_from_births(D: dict, r: float, lens: list[int]) -> dict[int, int]:
    cnt = {L: 0 for L in lens}
    with open(Path(D["stored_dir"]) / f"{D['stored_prefix']}_birth_summary.csv") as fh:
        for row in csv.DictReader(fh):
            b = row["births"].strip('"')
            bl = [float(x) for x in b.split(";")] if b else []
            if sum(1 for x in bl if x <= r + 0.0) >= 1:
                cnt[int(row["segment_length"])] += 1
    return cnt


def t3_ge1_at_radius(t3: Path, variant: str, r: float):
    d = at(read_rank_at_radius(t3 / f"rank_at_radius_{variant}.csv"), r)
    return {L: n - r0 for L, (n, r0) in d.items()}, {L: n for L, (n, r0) in d.items()}


def t3_ge1_on_grid(t3: Path, variant: str, r: float):
    lens, hm = read_heatmap(t3 / f"rank_heatmap_{variant}_grid_rank0.csv")
    v = at(hm, r)
    return None if v is None else {L: c for L, c in zip(lens, v)}


def first_radius_ge1(t3: Path, variant: str):
    """First stored grid radius with a segment of rank >= 1, and the grid maximum."""
    lens, hm = read_heatmap(t3 / f"rank_heatmap_{variant}_grid_rank0.csv")
    n_full = max(max(v) for v in hm.values())
    n_full_by_len = {L: max(hm[r][i] for r in hm) for i, L in enumerate(lens)}
    for r in sorted(hm):
        if any(hm[r][i] < n_full_by_len[L] for i, L in enumerate(lens)):
            return r, max(hm)
    return None, max(hm)


def seg_births(path: Path) -> dict:
    """{(length, run): [births]} of a births_<variant>.csv (T3) or of the stored birth_summary.csv."""
    out = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            b = row["births"].strip('"')
            out[(int(row["segment_length"]), int(row["run_index"]))] = [float(x) for x in b.split(";")] if b else []
    return out


def agreement(mine: dict, stored: dict, r: float) -> tuple[int, int, int]:
    """Segments with rank >= 1 at r in both, only in the stored run, only in the variant."""
    both = so = vo = 0
    for k, sb in stored.items():
        if k not in mine:
            continue
        a_ = any(x <= r for x in sb)
        b_ = any(x <= r for x in mine[k])
        both += a_ and b_
        so += a_ and not b_
        vo += b_ and not a_
    return both, so, vo


def h_class(s1: dict) -> tuple[float, str]:
    h = s1["max_consecutive_distance_package"]
    pc = s1["per_class"]
    best = None
    for c in ("flow", "cylinder", "jump", "corner_fill", "other"):
        if c in pc and abs(pc[c]["d_C_max"] - h) <= 1e-12 * max(1.0, abs(h)):
            best = c
    if best is None and "seam" in pc and abs(pc["seam"]["d_C_max"] - h) <= 1e-12 * max(1.0, abs(h)):
        sub = [k for k in ("seam_arc_to_cyl", "seam_cyl_to_arc") if k in pc and abs(pc[k]["d_C_max"] - h) <= 1e-12 * max(1.0, abs(h))]
        best = "seam (" + ("arc to cylinder" if sub and sub[0] == "seam_arc_to_cyl" else "cylinder to arc") + ")"
    return h, best or "?"


def g(x, n=4):
    if x is None:
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{x:.{n}g}"


def short(lab: str) -> str:
    return lab.replace("archived_", "")


def cmd_summarize(a) -> int:
    rows = []
    notes = []
    for lab in LABELS:
        rd = OUT / lab
        t3 = rd / "T3_window"
        if not (t3 / "modes_summary.json").exists():
            notes.append(f"{short(lab)}: not finished")
            continue
        D = load_descriptor(lab)
        s1 = json.loads((ARCH / lab / "T1" / "consecutive_summary.json").read_text())
        S = json.loads((t3 / "modes_summary.json").read_text())
        h, hc = h_class(s1)
        beta = S["beta1_Y"]
        val = S["validation"]["curve_vs_stored_births"]
        hmf = S["validation"].get("curve_vs_stored_heatmap_files", {})
        pk = S["validation"].get("package_direct", {})
        first = s1["smallest_grid_radius_above_bound"]
        fr = {v: first_radius_ge1(t3, v) for v in VARIANTS}
        corr_ok = S["n_unmapped_edges"]["corrected"] == 0
        stored_b = seg_births(Path(D["stored_dir"]) / f"{D['stored_prefix']}_birth_summary.csv")
        lit_b = {m: seg_births(t3 / f"births_{m}_literal.csv") for m in ("curve", "split", "cloud")}
        for r in D["report_radii"]:
            if r > h:
                continue  # above the bound: category (a), decided in the archived family, not one of the 54 rows
            cnt, nseg = {}, {}
            for v in VARIANTS:
                cnt[v], nseg[v] = t3_ge1_at_radius(t3, v, r)
            lens = sorted(nseg["curve_literal"])
            st = stored_at_radius(D, r, nseg["curve_literal"])
            stb = stored_from_births(D, r, lens)
            if st is None:
                st = stb
            st_cross = (st == stb)
            eq = {v: sum(1 for L in lens if cnt[v][L] == st[L]) for v in VARIANTS}
            tot = {v: sum(cnt[v].values()) for v in VARIANTS}
            tot_st = sum(st.values())

            def onset_final(c):
                """first length whose fraction of segments with rank >= 1 is >= 0.95, and that fraction at the longest length"""
                on = next((L for L in lens if c[L] / nseg["curve_literal"][L] >= 0.95), None)
                return on, c[lens[-1]] / nseg["curve_literal"][lens[-1]]
            of_st = onset_final(st)
            of = {v: onset_final(cnt[v]) for v in VARIANTS}
            maps_used = ("literal", "corrected") if corr_ok else ("literal",)
            same = {m: all(eq[f"{m}_{mp}"] == len(lens) for mp in maps_used) for m in ("curve", "split", "cloud")}
            agr = {m: agreement(lit_b[m], stored_b, r) for m in ("curve", "split", "cloud")}
            below = r <= h
            if not below:
                cat = "(a)"
            elif same["cloud"]:
                cat = "(b-cloud)"
            elif same["split"]:
                cat = "(b-split)"
            else:
                cat = "(c)"
            rs = S["repair_stats"]
            nsb = rs.get(f"all_len_le_{r}|literal", {}).get("n_sb_branch")
            nlist = rs.get(f"all_len_le_{r}|literal", {}).get("n_edges")
            fdiff = rs.get(f"all_len_le_{r}|literal", {}).get("frac_annotation_differs_between_maps")
            ndiff = None if fdiff is None or nlist is None else int(round(fdiff * nlist))
            # smallest stored radius above h and the cloud result there
            above = None
            if first is not None:
                above = {"radius": first, "stored": None, "cloud_literal": None, "cloud_corrected": None,
                         "split_literal": None, "split_corrected": None, "curve_literal": None}
                lens_hm, hm = read_heatmap(Path(D["stored_dir"]) / f"{D['stored_prefix']}_rank_heatmap_rank0.csv")
                v0 = at(hm, first)
                above["stored"] = sum(nseg["curve_literal"][L] - c for L, c in zip(lens_hm, v0)) if v0 else None
                for v in ("cloud_literal", "cloud_corrected", "split_literal", "split_corrected", "curve_literal"):
                    gg = t3_ge1_on_grid(t3, v, first)
                    above[v] = None if gg is None else sum(nseg["curve_literal"][L] - c for L, c in gg.items())
            rows.append({
                "run": short(lab), "stride": D["stride"], "boxsize": D["boxsize"], "C": s1["C"], "beta1_Y": beta, "r": r,
                "h": h, "h_class": hc, "n_segments": sum(nseg["curve_literal"].values()), "n_lengths": len(lens),
                "stored_ge1": tot_st, "stored_cross_check_births": st_cross,
                **{f"{v}_ge1": tot[v] for v in VARIANTS}, **{f"{v}_lengths_equal": eq[v] for v in VARIANTS},
                "onset95_stored": of_st[0], "final_fraction_stored": of_st[1],
                **{f"onset95_{v}": of[v][0] for v in VARIANTS}, **{f"final_fraction_{v}": of[v][1] for v in VARIANTS},
                "category": cat, "corrected_map_usable": corr_ok,
                **{f"{m}_literal_segments_{k}": agr[m][i] for m in ("curve", "split", "cloud") for i, k in enumerate(("both", "stored_only", "variant_only"))},
                "curve_validation_identical_births": f"{val['n_identical_births']} of {val['n_segments']}",
                "heatmap_file_cells_differing": sum(x["cells_differing"] for x in hmf.values()) if hmf else None,
                "package_direct": f"{pk.get('n_package_equals_stored')} of {pk.get('n_checked')}" if pk else None,
                "edges_listed_le_r": nlist, "edges_box_branch_ge2_le_r": nsb, "edges_annotation_differs_le_r": ndiff,
                "edges_annotation_differs_all": S["n_edges_annotation_differs_between_maps"], "edges_listed_all": S["n_edges_other"] + S["n_edges_consecutive"],
                "unmapped_edges": json.dumps(S["n_unmapped_edges"]),
                "split_first_grid_radius_ge1": fr["split_literal"][0], "cloud_first_grid_radius_ge1": fr["cloud_literal"][0],
                "split_first_grid_radius_ge1_corrected": fr["split_corrected"][0], "cloud_first_grid_radius_ge1_corrected": fr["cloud_corrected"][0],
                "grid_max": fr["cloud_literal"][1],
                "smallest_stored_radius_above_h": first,
                "above_stored": None if above is None else above["stored"],
                "above_curve": None if above is None else above["curve_literal"],
                "above_split_literal": None if above is None else above["split_literal"],
                "above_split_corrected": None if above is None else above["split_corrected"],
                "above_cloud_literal": None if above is None else above["cloud_literal"],
                "above_cloud_corrected": None if above is None else above["cloud_corrected"],
            })
    if not rows:
        print("no finished run")
        return 1
    dest = Path(a.out_dir) if a.out_dir else OUT
    dest.mkdir(parents=True, exist_ok=True)
    csv_path = dest / "summary_table.csv"
    if csv_path.exists():
        csv_path = dest / f"summary_table_{datetime.now().strftime('%H%M%S')}.csv"
    if not a.out_dir:
        guard(csv_path)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} with {len(rows)} rows; not finished: {notes}")

    def pair(lit, cor, r=None):
        if r is not None and not r["corrected_map_usable"]:
            return str(lit)
        return str(lit) if lit == cor else f"{lit} (corrected map {cor})"

    def cell(r, m):
        base = pair(r[f"{m}_literal_ge1"], r[f"{m}_corrected_ge1"], r)
        so, vo = r[f"{m}_literal_segments_stored_only"], r[f"{m}_literal_segments_variant_only"]
        return base + (f" [stored only {so}, {m} only {vo}]" if so or vo else "")

    def lens_eq(r, m):
        a_, b_ = r[f"{m}_literal_lengths_equal"], r[f"{m}_corrected_lengths_equal"]
        return f"{a_}" if (a_ == b_ or not r["corrected_map_usable"]) else f"{a_} ({b_})"

    def first(r, m):
        a_, b_ = r[f"{m}_first_grid_radius_ge1"], r[f"{m}_first_grid_radius_ge1_corrected"]
        s_ = "none up to " + g(r["grid_max"]) if a_ is None else g(a_)
        return s_ if (a_ == b_ or not r["corrected_map_usable"]) else s_ + " (corrected map " + ("none" if b_ is None else g(b_)) + ")"

    def onf(r, v):
        on = r["onset95_stored"] if v == "stored" else r[f"onset95_{v}"]
        fr_ = r["final_fraction_stored"] if v == "stored" else r[f"final_fraction_{v}"]
        return f"{'none' if on is None else on}, {fr_:.3f}"

    md = ["| run | stride | boxsize | C | beta1(Y) | reported r | bound h (class of its largest edge) | stored rank >= 1 | curve | split | cloud | lengths with the stored count: curve, split, cloud (of n) | onset length (95% of segments with rank >= 1) and fraction at the longest length: stored; split; cloud | category | first stored radius with rank >= 1: split, cloud | smallest stored radius above h: stored, curve, split, cloud |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["smallest_stored_radius_above_h"] is None:
            ab = f"none (grid ends at {g(r['grid_max'])})"
        else:
            ab = (f"r = {g(r['smallest_stored_radius_above_h'])}: {r['above_stored']}, {r['above_curve']}, "
                  f"{pair(r['above_split_literal'], r['above_split_corrected'], r)}, {pair(r['above_cloud_literal'], r['above_cloud_corrected'], r)}")
        md.append(f"| {r['run']} | {r['stride']} | {g(r['boxsize'])} | {g(r['C'])} | {r['beta1_Y']} | {g(r['r'])} | {g(r['h'])} ({r['h_class']}) | "
                  f"{r['stored_ge1']} of {r['n_segments']} | {cell(r, 'curve')} | "
                  f"{cell(r, 'split')} | {cell(r, 'cloud')} | "
                  f"{lens_eq(r, 'curve')}, {lens_eq(r, 'split')}, {lens_eq(r, 'cloud')} of {r['n_lengths']} | "
                  f"{onf(r, 'stored')}; {onf(r, 'split_literal')}; {onf(r, 'cloud_literal')} | {r['category']}{'' if r['corrected_map_usable'] else ' (literal map only: the corrected map leaves unmapped edges)'} | "
                  f"{first(r, 'split')}; {first(r, 'cloud')} | {ab} |")
    # one line per run: what the tool listed and mapped, and the validation of mode curve against the stored run
    rmd = ["| run | samples after the stride | window W | consecutive edges + other pairs listed | edges whose annotation differs between the two maps (all listed edges; of length <= r_max) | unmapped edges (literal, corrected) | curve (literal) births equal to the stored births | stored heatmap cells that differ (files compared, cells) | package rerun on 20 stored segments equals stored | wall time (min) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in LABELS:
        t3 = OUT / lab / "T3_window"
        if not (t3 / "modes_summary.json").exists():
            continue
        S = json.loads((t3 / "modes_summary.json").read_text())
        st = json.loads((OUT / lab / "status.json").read_text())
        rr_ = [r for r in rows if r["run"] == short(lab)]
        v = S["validation"]["curve_vs_stored_births"]
        hmf = S["validation"].get("curve_vs_stored_heatmap_files", {})
        pk = S["validation"].get("package_direct", {})
        nd = sum(x["cells_differing"] for x in hmf.values())
        nc = sum(x["cells_compared"] for x in hmf.values())
        un = S["n_unmapped_edges"]
        rmd.append(f"| {short(lab)} | {S['n_samples']} | {S['window']} | {S['n_edges_consecutive']} + {S['n_edges_other']} | "
                   f"{S['n_edges_annotation_differs_between_maps']} ({rr_[-1]['edges_annotation_differs_le_r'] if rr_ else 'n/a'}) | {un['literal']}, {un['corrected']} | "
                   f"{v['n_identical_births']} of {v['n_segments']} | {nd} ({len(hmf)} files, {nc} cells) | {pk.get('n_package_equals_stored')} of {pk.get('n_checked')} | {st['seconds'] / 60:.0f} |")
    rmd_path = dest / "runs_table.md"
    if rmd_path.exists():
        rmd_path = dest / f"runs_table_{datetime.now().strftime('%H%M%S')}.md"
    if not a.out_dir:
        guard(rmd_path)
    rmd_path.write_text("\n".join(rmd) + "\n")
    print(f"wrote {rmd_path}")
    md_path = dest / "table.md"
    if md_path.exists():
        md_path = dest / f"table_{datetime.now().strftime('%H%M%S')}.md"
    if not a.out_dir:
        guard(md_path)
    md_path.write_text("\n".join(md) + "\n")
    print(f"wrote {md_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    w = sub.add_parser("worker")
    w.add_argument("--name", required=True)
    w.add_argument("--only", nargs="*", default=[])
    sm = sub.add_parser("summarize")
    sm.add_argument("--out-dir", default="", help="write the tables here instead of OUT (for a look at partial results)")
    a = ap.parse_args()
    return {"plan": cmd_plan, "worker": cmd_worker, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
