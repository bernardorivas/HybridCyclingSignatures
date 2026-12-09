"""Reviewed entry point of the Ex3 analysis (2026-11-18). Same arguments and outputs as ``analyze.py``.

It imports ``analyze``, ``ex3_models`` and ``ex3_topology`` unchanged and replaces, at import time, only the items below.
No rule of the analysis changes: metric, C values, sampling, refinement target, tube rule (R = 3 w / 8, t_max = w / 4),
thresholds, categories and the cloud-mode treatment of the curve hypothesis are those of ``analyze.py``.

Differences from ``analyze.py``:
1. Precision. Every model evaluation is in float64: the encoder and the decoder are cast to float64 (the float32
   weights are represented exactly), inputs are not rounded to float32, and the Jacobian-vector products of the seam
   part take and return float64. The rollout field was already a float64 copy. In float32 the encoder noise (about 2e-7)
   makes the finite-difference directions at the full sampling resolution noise of order 1e-2, above the refinement
   target delta / 4, and the topology part fails ("zero finite difference inside a piece") on learned models. This
   supersedes ``analyze_f64.py``, which did the same except that its Jacobian-vector products ran on float32 inputs.
2. Edge budget of the rank scan (``tube_analysis``). ``analyze.py`` doubles the scan radius and stops at the edge budget
   (10^7 pairs) without processing the radius in between, so a scan could stop below the bound h (archived 5.02-degree
   daughter at C = 1: stopped at t = 0.096 with h = 0.103). Here, when the doubled radius exceeds the budget, the radius
   is bisected down to the largest value within the budget, that batch is processed, and the scan stops there. The
   d_C distances of a batch are computed in chunks of 10^6 pairs (memory). Edges are still processed in increasing
   length, so on every scan that did not hit the budget the output is identical to ``analyze.py``.
3. Reporting. Each topology row also carries ``scan_stopped``, ``radius_scanned``, ``scan_reached_h`` and, per field,
   ``F*_status`` ("onset", "no onset up to t_max", or "not resolved: scan stopped at the edge budget below ...").
4. Phase map (``phase_map_checks.py``). Each row carries the single-valuedness test, the windings under two other phase
   maps, and for per-slope tubes the explicit homology [daughter] = k [Gamma] in H_1(Y_rho) with its radius rho, and a
   reviewed class status ``integer_class_status_reviewed``. The column ``integer_class_status`` of ``analyze.py`` is kept.
5. Failures. ``analyze.topology_for_set`` runs once per C, and an exception (for example a period-1 lift that cannot
   be built) becomes an error row for that set and C instead of ending the run without a topology file.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import ex3_models  # noqa: E402
import ex3_topology as topo  # noqa: E402
from phase_map_checks import class_status, phase_map_checks  # noqa: E402

REVIEW_VERSION = "analyze_reviewed 2026-11-18"
PAIR_CHUNK = 1_000_000
BISECTIONS = 14

# ----------------------------------------------------------------------
# 1. Precision
# ----------------------------------------------------------------------

_orig_init = ex3_models.LoadedModel.__init__


def _init64(self, *a, **k):
    _orig_init(self, *a, **k)
    self.nets.encoder.double()
    self.nets.decoder.double()


def _encoder_torch64(self, x_psi_aug: torch.Tensor, phi: float) -> torch.Tensor:
    x = x_psi_aug.to(torch.float64)
    if self.coords == "theta":
        shift = torch.zeros(x.shape[-1], dtype=torch.float64)
        shift[:2] = phi
        x = x - shift
    return self.nets.encoder(x)


@torch.no_grad()
def _encode64(self, x_psi_aug: np.ndarray, phi: float, batch: int = 65536) -> np.ndarray:
    x = self.to_input(x_psi_aug, phi)
    flat = x.reshape(-1, x.shape[-1])
    out = [self.nets.encoder(torch.as_tensor(flat[i:i + batch], dtype=torch.float64)).numpy()
           for i in range(0, len(flat), batch)]
    z = np.concatenate(out) if out else np.zeros((0, self.cfg.latent_dim))
    return z.reshape(*x.shape[:-1], z.shape[-1])


@torch.no_grad()
def _decode64(self, z: np.ndarray, phi: float) -> np.ndarray:
    return self.from_output(self.nets.decoder(torch.as_tensor(z, dtype=torch.float64)).numpy(), phi)


def _jvp64(model, x: np.ndarray, v: np.ndarray, phi: float) -> np.ndarray:
    xt = torch.as_tensor(np.asarray(x, dtype=np.float64))
    vt = torch.as_tensor(np.asarray(v, dtype=np.float64))
    _, out = torch.autograd.functional.jvp(lambda inp: model.encoder_torch(inp, phi), (xt,), (vt,))
    return out.numpy()


ex3_models.LoadedModel.__init__ = _init64
ex3_models.LoadedModel.encode = _encode64
ex3_models.LoadedModel.decode = _decode64
ex3_models.LoadedModel.encoder_torch = _encoder_torch64
analyze._jvp = _jvp64

# ----------------------------------------------------------------------
# 2. Rank scan with budget bisection (otherwise ex3_topology.tube_analysis line by line)
# ----------------------------------------------------------------------

wrap = topo.wrap


def _dc_pairs_chunked(P, U, pairs, C):
    d = np.empty(len(pairs))
    for a in range(0, len(pairs), PAIR_CHUNK):
        b = min(len(pairs), a + PAIR_CHUNK)
        d[a:b] = topo.dc_pair(P[pairs[a:b, 0]], U[pairs[a:b, 0]], P[pairs[a:b, 1]], U[pairs[a:b, 1]], C)
    return d


def tube_analysis_reviewed(lift, tube, *, r0_factor: float = 4.0, max_edges: int = 10_000_000) -> dict:
    if abs(lift.C - tube.C) > 0:
        raise ValueError("lift and tube use different C")
    C = lift.C
    near_idx, near_d = topo.nearest_dc(lift.P, lift.U, tube.P, tube.U, C)
    phase = tube.phase[near_idx]
    contained = near_d <= tube.R
    n = len(lift.P)
    nxt = np.roll(np.arange(n), -1)
    theta_consec = wrap(phase[nxt] - phase)
    winding = float(theta_consec.sum())
    consec_d = np.append(topo.dc_steps(lift.P, lift.U, C), topo.dc_pair(lift.P[-1], lift.U[-1], lift.P[0], lift.U[0], C))
    out = {
        "n_samples": n,
        "h": lift.info["h"], "h_flow": lift.info["h_flow"], "gap_max": lift.info["gap_max"],
        "offset_bound": lift.info["h"] / 2.0,
        "delta": lift.delta,
        "tube": tube.name, "tube_w": tube.w, "tube_R": tube.R, "tube_t_max": tube.t_max,
        "sup_distance_to_core": float(near_d.max()),
        "sup_attained_at_kind": topo.esl.KIND_NAMES[int(lift.kind[int(np.argmax(near_d))])],
        "sup_distance_to_core_arc_and_bridge_only": float(near_d[lift.kind != topo.CORNER].max()),
        "fraction_contained": float(contained.mean()),
        "contained": bool(contained.all()),
        "winding": winding,
        "integer_class": int(round(winding)),
        "winding_rounding_error": abs(winding - round(winding)),
        "max_abs_theta_consecutive": float(np.abs(theta_consec).max()),
        "consecutive_edges_above_t_max": int((consec_d > tube.t_max).sum()),
    }
    tree = cKDTree(lift.P)
    parent = np.arange(n)
    pot = np.zeros(n, dtype=np.int64)

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        acc = 0
        for y in reversed(path):
            acc += pot[y]
            pot[y] = acc
            parent[y] = x
        return x

    def n_pairs(rr):
        return (int(tree.count_neighbors(tree, rr)) - n) // 2

    g = 0
    events = []
    first_cycle_t = None
    max_abs_theta = 0.0
    sep = {}
    r_prev = -1.0
    r = min(tube.t_max, r0_factor * lift.delta)
    n_edges = 0
    stopped = "t_max"
    budget_hit = False
    while True:
        if n_pairs(r) > max_edges:
            # Review change: bisect down to the largest radius within the budget, process it, then stop.
            lo, hi = max(r_prev, 0.0), r
            for _ in range(BISECTIONS):
                mid = 0.5 * (lo + hi)
                if n_pairs(mid) > max_edges:
                    hi = mid
                else:
                    lo = mid
            if lo <= max(r_prev, 0.0):
                stopped = "edge budget"
                break
            r = lo
            budget_hit = True
        pairs = tree.query_pairs(r=r, output_type="ndarray")
        if len(pairs):
            d = _dc_pairs_chunked(lift.P, lift.U, pairs, C)
            sel = (d <= r) & (d > r_prev)
            pairs = pairs[sel]; d = d[sel]
        else:
            d = np.zeros(0)
        order = np.argsort(d, kind="stable")
        pairs = pairs[order]; d = d[order]
        n_edges += len(d)
        if n_edges > max_edges:
            stopped = "edge budget"
            break
        if len(d):
            I, J = pairs[:, 0], pairs[:, 1]
            th = wrap(phase[J] - phase[I])
            nab = np.round(th - (phase[J] - phase[I])).astype(np.int64)
            max_abs_theta = max(max_abs_theta, float(np.abs(th).max()))
            cls = topo.lag_class(lift.phase_own[I], lift.phase_own[J], lift.m)
            for c in np.unique(cls[cls > 0]):
                v = float(d[cls == c].min())
                sep[int(c)] = min(sep.get(int(c), np.inf), v)
            for e in range(len(d)):
                a, b = int(I[e]), int(J[e])
                ra, rb = find(a), find(b)
                pa = 0 if ra == a else int(pot[a])
                pb = 0 if rb == b else int(pot[b])
                if ra != rb:
                    parent[rb] = ra
                    pot[rb] = pa + int(nab[e]) - pb
                else:
                    s = pa + int(nab[e]) - pb
                    if s != 0:
                        if first_cycle_t is None:
                            first_cycle_t = float(d[e])
                        g_new = int(math.gcd(g, abs(s)))
                        if g_new != g:
                            g = g_new
                            events.append((float(d[e]), g))
                        if g == 1:
                            break
        r_scanned = r
        if g == 1:
            stopped = "g = 1"
            break
        if budget_hit:
            stopped = "edge budget"
            break
        if r >= tube.t_max:
            break
        r_prev = r
        r = min(tube.t_max, 2.0 * r)
    if stopped == "edge budget" and not budget_hit:
        r_scanned = max(r_prev, 0.0)
    out["gcd_events"] = [{"t": t, "offset_radius": t / 2.0, "g": gg, "above_bound": t >= lift.info["h"]} for t, gg in events]
    out["radius_scanned"] = r_scanned
    out["stopped"] = stopped
    out["n_edges_processed"] = n_edges
    out["max_abs_theta_edges"] = max_abs_theta
    out["cocycle_condition_holds"] = bool(max_abs_theta < 1.0 / 3.0)
    out["first_cycle_t"] = first_cycle_t

    def threshold(pred):
        for t, gg in events:
            if gg != 0 and pred(gg):
                return t
        return None

    out["F2_threshold"] = threshold(lambda gg: gg % 2 == 1)
    for p in topo.ODD_PRIMES:
        out[f"F{p}_threshold"] = threshold(lambda gg, p=p: gg % p != 0)
    out["strand_separation_by_lag_class"] = {str(k): v for k, v in sorted(sep.items())}
    out["strand_separation_lower_bound_unseen"] = r_scanned
    odd = [v for k, v in sep.items() if k % 2 == 1]
    out["min_odd_lag_separation"] = min(odd) if odd else None
    # Review addition 4: phase-map checks.
    out["phase_map"] = phase_map_checks(lift, tube)
    return out


topo.tube_analysis = tube_analysis_reviewed

# ----------------------------------------------------------------------
# 3. Rows
# ----------------------------------------------------------------------

_orig_rows = analyze.topology_rows


def _blocks(topo_res):
    for name, res in topo_res.items():
        for C, cres in res["C"].items():
            for lab, v in cres["per_slope"].items():
                if "error" not in v:
                    yield (name, C, "per_slope", lab), v["daughter"]
            if cres.get("shared") and cres["shared"].get("daughter"):
                for lab, v in cres["shared"]["daughter"].items():
                    yield (name, C, "shared", lab), v


def topology_rows_reviewed(topo_res, exact_ref):
    rows = _orig_rows(topo_res, exact_ref)
    by_key = dict(_blocks(topo_res))
    for row in rows:
        if "error" in row:
            continue
        rd = by_key[(row["set"], row["C"], row["tube"], row["slope"])]
        h, rs, st = rd["h"], rd["radius_scanned"], rd["stopped"]
        row["scan_stopped"] = st
        row["radius_scanned"] = rs
        row["scan_reached_h"] = bool(st == "g = 1" or rs >= h)
        for fld in ["F3", "F43", "F2"]:
            t = rd.get(f"{fld}_threshold")
            if t is not None:
                row[f"{fld}_status"] = "onset"
            elif st == "edge budget":
                row[f"{fld}_status"] = f"not resolved: scan stopped at the edge budget at t = {rs:.6g}"
            else:
                row[f"{fld}_status"] = f"no onset up to t_max = {rd['tube_t_max']:.6g}"
        pm = rd["phase_map"]
        row["phase_spread_max"] = pm["phase_spread_max"]
        row["winding_position_only"] = pm["winding_position_only"]
        row["winding_half_core"] = pm["winding_half_core"]
        eh = pm.get("explicit_homology") or {}
        row["explicit_homology_k_walk"] = eh.get("k_walk")
        row["explicit_homology_rho"] = eh.get("rho_max")
        row["explicit_homology_rho_over_R"] = eh.get("rho_max_over_R")
        row["explicit_homology_rho_over_half_w"] = eh.get("rho_max_over_half_w")
        row["integer_class_status_reviewed"] = class_status(rd, pm, rd["tube_R"], rd["tube_w"])
        row["analysis_version"] = REVIEW_VERSION
    return rows


analyze.topology_rows = topology_rows_reviewed

# ----------------------------------------------------------------------
# 5. A failing period-1 lift no longer aborts the whole analysis
# ----------------------------------------------------------------------

_orig_topology_for_set = analyze.topology_for_set


def topology_for_set_reviewed(name, entry, orbits, C_values, samples_per_stride, daughter_slopes, log) -> dict:
    """``analyze.topology_for_set`` called once per C. In ``analyze.py`` the period-1 lifts are built outside the
    per-daughter ``try``, so one failing model stopped the run and no topology file was written. Here the failure
    becomes an error row for that set and C. The C iterations of the original are independent, so results agree."""
    res = {"set": name, "arm": entry["arm"], "C": {}}
    for C in C_values:
        try:
            r = _orig_topology_for_set(name, entry, orbits, [C], samples_per_stride, daughter_slopes, log)
            if "pc_rule" in r:
                res["pc_rule"] = r["pc_rule"]
            res["C"][str(C)] = r["C"][str(C)]
        except Exception as exc:  # noqa: BLE001
            log(f"  {name} C={C} failed: {exc!r}")
            res["C"][str(C)] = {"per_slope": {lab: {"error": f"set-level failure: {exc!r}"} for lab in daughter_slopes},
                                "shared": None}
    return res


analyze.topology_for_set = topology_for_set_reviewed

if __name__ == "__main__":
    raise SystemExit(analyze.main())
