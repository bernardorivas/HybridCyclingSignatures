"""Analysis of the F_43 step of E2c (2026-11-19). Reads only; writes f43_2026-11-19/f43_results.json (refuses to overwrite).

Rules, fixed before any F_43 number was read:
1. Reproduction (F_2, F_3): every births file of f43_rips_h1.jl must reproduce the stored columns start, length,
   birth_F2, birth_F3, gcd, edges_scanned character for character. Every F_2 barcode at threshold 2R must equal the
   stored F_2 barcode truncated at 2R: the bars with birth <= 2R, with death replaced by Inf when it exceeds 2R,
   compared character for character after sorting.
2. Integer index: g(t) is read from g_history (the last change at an edge length <= t, 0 before the first). Checks:
   the last history entry equals the gcd column; the birth over F_p recomputed from the history (first t with
   g(t) != 0 and p not dividing g(t)) equals the birth columns for p = 2, 3, 43. Every value of g that occurs is listed.
3. Ranks: rank over F_p at t is 1 iff birth_Fp <= t. Compared over the rank grid of analyze.py (200 logarithmic
   values from 1e-4 to the largest T of the system and level), at grid points t <= min(2R, tmax) where the
   embedding has a tube, and at t <= tmax for every file. Also at t = 2R itself, with g(2R) listed.
4. Tubes: b1 over F_43 and F_2 at 2R = number of bars with death Inf in the barcode at threshold 2R. Cocycle
   condition at 2R recomputed from the points and the phase: max |theta| over the edges with d <= 2R, below 1/3,
   theta = lift of phase(j) - phase(i) to (-1/2, 1/2]; normalization: g(2R) = 1 for the full trajectory (row 0).
5. Bound: h = largest distance between consecutive samples in the metric of the level (seams included), recomputed;
   R = t/2, h/2; category (a) if t > h, (b-cloud) otherwise.
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "outputs", "embedding_independence_2026-11-18"))
OUT = os.path.join(ROOT, "f43_2026-11-19")
T_MIN, N_GRID = 1e-4, 200
PRIMES = (2, 3, 43)


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def parse_hist(s):
    if s is None or s == "":
        return []
    out = []
    for item in s.split(";"):
        t, g = item.rsplit(":", 1)
        out.append((float(t), int(g)))
    return out


def g_at(hist, t):
    g = 0
    for tt, gg in hist:
        if tt <= t:
            g = gg
        else:
            break
    return g


def birth_from_hist(hist, p):
    for t, g in hist:
        if g != 0 and g % p != 0:
            return t
    return math.inf


def fl(s):
    return float(s.replace("Inf", "inf"))


def dist_matrix(X, metric):
    if metric == "euclid":
        npos, C = X.shape[1], None
    else:
        _, a, b = metric.split(",")
        npos, C = int(a), float(b)
    P = X[:, :npos]
    G = P @ P.T
    sq = np.diag(G)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0))
    if C is not None:
        U = X[:, npos:]
        Gu = U @ U.T
        su = np.diag(Gu)
        Du = C * np.sqrt(np.maximum(su[:, None] + su[None, :] - 2 * Gu, 0.0))
        D = np.maximum(D, Du)
    return D


def consecutive_max(X, metric):
    if metric == "euclid":
        return float(np.max(np.linalg.norm(np.diff(X, axis=0), axis=1)))
    _, a, b = metric.split(",")
    npos, C = int(a), float(b)
    dX = np.diff(X, axis=0)
    return float(np.max(np.maximum(np.linalg.norm(dX[:, :npos], axis=1), C * np.linalg.norm(dX[:, npos:], axis=1))))


def cat(t, h):
    return "(a)" if t > h else "(b-cloud)"


def main():
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "f43_results.json")
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    meta = json.load(open(os.path.join(OUT, "tubes.json")))
    res = {s: json.load(open(os.path.join(ROOT, s, "results_reviewed.json"))) for s in ("rimless", "compass_phi007")}
    lev_meta = {s: json.load(open(os.path.join(ROOT, s, "julia", "levels.json"))) for s in ("rimless", "compass_phi007")}
    tubes = {(t["system"], t["level"], t["embedding"]): t for t in meta["tubes"]}
    out = {"rules": __doc__, "births": {}, "tubes": {}}

    # ---- births ----
    for new, bm in meta["births"].items():
        system = bm["system"]
        base = os.path.basename(bm["stored"])[len("births_"):-4] if system != "validation_cyclingsignatures" else None
        emb, level = (base.split("__") if base else ("e2_corner_filled_boxsize0p3", "corner_E2"))
        entry = {"system": system, "level": level, "embedding": emb, "tmax": bm["tmax"], "metric": bm["metric"]}
        if not os.path.exists(new):
            entry["status"] = "missing"
            out["births"][f"{system}/{emb}/{level}"] = entry
            continue
        A = read_csv_rows(bm["stored"])
        B = read_csv_rows(new)
        assert A[0] == ["start", "length", "birth_F2", "birth_F3", "gcd", "edges_scanned"], A[0]
        assert B[0][:7] == ["start", "length", "birth_F2", "birth_F3", "birth_F43", "gcd", "edges_scanned"], B[0]
        A, B = A[1:], B[1:]
        entry["segments"] = len(B)
        mism = 0
        for ra, rb in zip(A, B):
            if ra != [rb[0], rb[1], rb[2], rb[3], rb[5], rb[6]]:
                mism += 1
        entry["reproduction_mismatches_vs_stored"] = mism + abs(len(A) - len(B))
        hist_bad = 0
        gvals = {}
        b = {p: [] for p in PRIMES}
        hists = []
        for rb in B:
            h = parse_hist(rb[7] if len(rb) > 7 else "")
            hists.append(h)
            last = h[-1][1] if h else 0
            if last != int(rb[5]):
                hist_bad += 1
            for col, p in ((2, 2), (3, 3), (4, 43)):
                v = fl(rb[col])
                b[p].append(v)
                if birth_from_hist(h, p) != v:
                    hist_bad += 1
            for _, g in h:
                gvals[g] = gvals.get(g, 0) + 1
        entry["history_inconsistencies"] = hist_bad
        entry["g_values_in_histories"] = {str(k): v for k, v in sorted(gvals.items())}
        entry["segments_with_history_not_ending_at_change_to_1_or_empty"] = sum(1 for h in hists if h and h[-1][1] != 1)
        entry["segments_g_ever_ne_1"] = sum(1 for h in hists if any(g != 1 for _, g in h))
        b = {p: np.array(v) for p, v in b.items()}
        for p, q in ((43, 2), (43, 3), (2, 3)):
            d = ~((b[p] == b[q]) | (np.isinf(b[p]) & np.isinf(b[q])))
            entry[f"segments_birth_F{p}_ne_F{q}"] = int(d.sum())
        entry["full_trajectory"] = {"birth_F2": b[2][0], "birth_F3": b[3][0], "birth_F43": b[43][0], "g_history": B[0][7] if len(B[0]) > 7 else ""}
        # rank grid
        if system != "validation_cyclingsignatures":
            Tmax = max(v["T"] for k, v in lev_meta[system].items() if k.endswith("__" + level))
            grid = np.geomspace(T_MIN, Tmax, N_GRID)
            tg = grid[grid <= bm["tmax"]]
            entry["grid_points_le_tmax"] = int(len(tg))
            for p, q in ((43, 2), (43, 3)):
                rp = b[p][:, None] <= tg[None, :]
                rq = b[q][:, None] <= tg[None, :]
                entry[f"grid_cells_le_tmax_rank_F{p}_ne_F{q}"] = int((rp != rq).sum())
            entry["grid_cells_le_tmax"] = int(len(B) * len(tg))
            E = res[system]["levels"][level]["embeddings"][emb]
            two_R = E.get("two_R")
            entry["two_R"] = two_R
            if two_R is not None:
                tt = tg[tg <= two_R]
                entry["grid_points_le_2R"] = int(len(tt))
                for p, q in ((43, 2), (43, 3)):
                    rp = b[p][:, None] <= tt[None, :]
                    rq = b[q][:, None] <= tt[None, :]
                    entry[f"grid_cells_le_2R_rank_F{p}_ne_F{q}"] = int((rp != rq).sum())
                g2R = [g_at(h, two_R) for h in hists]
                cnt = {}
                for g in g2R:
                    cnt[g] = cnt.get(g, 0) + 1
                entry["g_at_2R_counts"] = {str(k): v for k, v in sorted(cnt.items())}
                for p in PRIMES:
                    entry[f"rank1_at_2R_F{p}"] = int(sum(1 for g in g2R if g != 0 and g % p != 0))
                entry["g_at_2R_full_trajectory"] = g2R[0]
                ln = np.array([int(r[1]) for r in B])
                # rank at 2R of segments of at least one lap, as in the note (lap = samples / laps)
        else:
            tg = np.linspace(0.0, 0.3, 101)
            for p, q in ((43, 2), (43, 3)):
                rp = b[p][:, None] <= tg[None, :]
                rq = b[q][:, None] <= tg[None, :]
                entry[f"grid_cells_rank_F{p}_ne_F{q}"] = int((rp != rq).sum())
            entry["grid_cells"] = int(len(B) * len(tg))
        out["births"][f"{system}/{emb}/{level}"] = entry

    # ---- tubes ----
    for key, t in tubes.items():
        system, level, emb = key
        E = res[system]["levels"][level]["embeddings"][emb]
        two_R = t["two_R"]
        entry = {"system": system, "level": level, "embedding": emb, "two_R": two_R, "R": two_R / 2}
        X = np.loadtxt(t["points"])
        h = consecutive_max(X, t["metric"])
        entry.update({"h": h, "h_half": h / 2, "h_stored_max_consecutive": E.get("max_consecutive"),
                      "category_2R": cat(two_R, h), "two_R_over_h": two_R / h})
        phase = np.loadtxt(os.path.join(ROOT, system, "julia", "phase_corner.csv" if level == "corner" else "phase_interior.csv"))
        D = dist_matrix(X, t["metric"])
        iu = np.triu_indices(len(X), 1)
        d = D[iu]
        delta = phase[iu[1]] - phase[iu[0]]
        theta = delta - np.round(delta)
        theta[theta == -0.5] = 0.5
        m = d <= two_R
        entry["edges_le_2R_numpy"] = int(m.sum())
        entry["max_abs_theta_at_2R"] = float(np.max(np.abs(theta[m])))
        entry["max_abs_theta_at_2R_stored"] = E.get("cocycle_max_abs_theta_at_2R")
        bad = d[np.abs(theta) >= 1.0 / 3.0]
        entry["first_edge_length_with_abs_theta_ge_1_3"] = float(bad.min()) if bad.size else None
        entry["cocycle_condition_holds_at_2R"] = bool(entry["max_abs_theta_at_2R"] < 1.0 / 3.0)
        del D
        for p in (2, 43):
            path = t[f"out_F{p}"]
            if not os.path.exists(path):
                entry[f"F{p}"] = "missing"
                continue
            rows = read_csv_rows(path)[1:]
            entry[f"b1_at_2R_F{p}"] = sum(1 for r in rows if r[1] == "Inf")
            entry[f"bars_F{p}"] = len(rows)
            if p == 2:
                st = read_csv_rows(t["stored_bars"]["2"]["path"])[1:]
                Tst = t["stored_bars"]["2"]["T"]
                assert Tst >= two_R
                trunc = sorted([[r[0], r[1] if (r[1] != "Inf" and fl(r[1]) <= two_R) else "Inf"] for r in st if fl(r[0]) <= two_R],
                               key=lambda r: (fl(r[0]), fl(r[1])))
                mine = sorted(rows, key=lambda r: (fl(r[0]), fl(r[1])))
                entry["F2_vs_stored_truncated_identical"] = (trunc == mine)
                entry["F2_stored_truncated_bars"] = len(trunc)
        if "bars_F2" in entry and "bars_F43" in entry:
            r2 = read_csv_rows(t["out_F2"])[1:]
            r43 = read_csv_rows(t["out_F43"])[1:]
            entry["F43_bars_identical_to_F2"] = (r2 == r43)
            if "3" in t["stored_bars"] and os.path.exists(t["stored_bars"]["3"]["path"]):
                st3 = read_csv_rows(t["stored_bars"]["3"]["path"])[1:]
                tr3 = sorted([[r[0], r[1] if (r[1] != "Inf" and fl(r[1]) <= two_R) else "Inf"] for r in st3 if fl(r[0]) <= two_R],
                             key=lambda r: (fl(r[0]), fl(r[1])))
                entry["F43_vs_stored_F3_truncated_identical"] = (tr3 == sorted(r43, key=lambda r: (fl(r[0]), fl(r[1]))))
                entry["b1_at_2R_stored_F3_truncated"] = sum(1 for r in tr3 if r[1] == "Inf")
            inf43 = [fl(r[0]) for r in r43 if r[1] == "Inf"]
            entry["F43_infinite_bar_births"] = inf43
        bk = f"{system}/{emb}/{level}"
        if bk in out["births"] and "full_trajectory" in out["births"][bk]:
            ft = out["births"][bk]["full_trajectory"]
            entry["full_birth_F43"] = ft["birth_F43"]
            entry["full_birth_F43_R"] = ft["birth_F43"] / 2
            entry["category_full_birth"] = cat(ft["birth_F43"], h)
            entry["g_at_2R_full_trajectory"] = out["births"][bk].get("g_at_2R_full_trajectory")
        out["tubes"][bk] = entry

    with open(dst, "w") as f:
        json.dump(out, f, indent=1, default=lambda o: None if (isinstance(o, float) and math.isinf(o)) else o)
    print("wrote", dst)


if __name__ == "__main__":
    main()
