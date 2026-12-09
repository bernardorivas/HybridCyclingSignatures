"""Analysis of the Example 3 training comparison on any set of trained models.

Model sets. A set maps slopes to models: ``independent`` and ``pc`` sets (one run per slope and seed, found from ``ex3_run.json`` under ``--runs-root``), ``joint`` sets (one run for all slopes), the archived per-slope reference models (``--archived``, absolute angles: every state is translated to the coordinates the model was trained in), and the exact-suspension embedding (``--exact``, topology only, the E4 reference recomputed by the same code). Single runs can be added with ``--run-dir``.

Parts (every rule fixed in advance, see ``Ex3-training-comparison.md``):

(i) Per-slope fit on the held-out set of each slope (seed 1000, 100 trajectories of 600 steps, psi):
    reconstruction ``|D(E(x)) - x|`` over all held-out relaxed samples (mean, p95, max);
    rollout: ``z_0 = E(x_0)`` of every held-out trajectory integrated by the model's field at the slope for ``ROLLOUT_STEPS`` steps (dopri5, rtol 1e-7, atol 1e-9), decoded, error ``|x_hat_k - x_k|`` (per trajectory RMS over the horizon and the final error; mean and p95 over trajectories);
    gluing gap ``|E(g, 1) - E(r(g), 0)|`` at every held-out impact (g read from the cylinder samples, r the shared psi reset), also relative to the median latent step ``|E(x_{k+1}) - E(x_k)|`` over flow edges;
    seam direction defect: the angle between the arc direction ``J_E(g, 0) (f(g), 0)`` and the bridge direction ``J_E(g, 0) e_s`` at cylinder entry, and between ``J_E(g, 1) e_s`` and ``J_E(r(g), 0) (f(r(g)), 0)`` at exit (exact Jacobian-vector products), with the speed ratio bridge / arc.
(ii) Chart consistency between consecutive slopes (order 0.07 rad, 4.75, 5.00, 5.02, 5.20 degrees) on shared psi states: the first ``CHART_TRAJ`` held-out trajectories of each of the two slopes. Displacement ``|E_b(x) - E_a(x)|``; the E2c distortion functions (``embedding_independence/analyze.py``): exact moduli omega and omega' at fixed radii, s and c at ``rho* = 3`` times the median consecutive distance of the domain chart (the E2c cutoff rule) and over all pairs. Identity for the joint set by construction (computed anyway).
(iii) Topology above the curve-resolution bound (``ex3_topology.py``) for the daughters at 4.75, 5.00 and 5.02 degrees, at ``C`` in ``C_VALUES`` (primary first), in per-slope tubes and, where the set has one chart, in the shared tube around the period-1 orbits of all five slopes. Predictor-corrector sets use the shared tube only if ``delta_PC <= w_shared / 8``, with ``delta_PC`` the largest ``|E_k(x) - E_{k-1}(x)|`` over the exact-orbit inputs of slopes k-1 and k (period-1 and daughter, every 10th fine sample) and ``w_shared`` the width of that set's shared tube. Thresholds t and offset radii t/2 are reported with the bound h, h/2, and the audit category ((a) for t >= h, (b-cloud) below; the graph method never adds free consecutive edges).
(iv) Compute time per run and per arm from ``ex3_run.json``.

Outputs go to a new ``--out-dir``: ``fit.csv``, ``chart_consistency.csv``, ``topology.json``, ``topology.csv``, ``compute.csv``, ``analysis.json``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE_ROOT = PLANNED.parent
for p in (str(CODE_ROOT), str(HERE), str(PLANNED)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ex3_topology as topo  # noqa: E402
from ex3_data import load_dataset  # noqa: E402
from ex3_models import LoadedModel, load_archived, load_run  # noqa: E402
from psi_system import SLOPE_BY_LABEL, SLOPE_ORDER, reset_psi, vector_field_psi  # noqa: E402

_spec = importlib.util.spec_from_file_location("e2c_analyze", PLANNED / "embedding_independence" / "analyze.py")
e2c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2c)

ROLLOUT_STEPS = 100
ROLLOUT_RTOL, ROLLOUT_ATOL = 1e-7, 1e-9
CHART_TRAJ = 2
MODULUS_RADII = (0.01, 0.03, 0.1, 0.3)
RHO_FACTOR = 3.0
C_VALUES = (1.0, 0.3)  # primary first: C = 1 is the C of the E4 exact values
DAUGHTER_SLOPES = ("phi_1", "phi_2", "phi_3")
PC_SHARED_FRACTION = 1.0 / 8.0
PC_RULE_SUBSAMPLE = 10


# ----------------------------------------------------------------------
# Model sets
# ----------------------------------------------------------------------


def discover_runs(runs_root: Path):
    sets = {}
    for side_path in sorted(Path(runs_root).glob("**/ex3_run.json")):
        side = json.loads(side_path.read_text())
        if side.get("status") != "complete":
            continue
        add_run(sets, side_path.parent, side)
    return sets


def add_run(sets, run_dir: Path, side=None):
    side = side or json.loads((Path(run_dir) / "ex3_run.json").read_text())
    model = load_run(run_dir)
    model.sidecar = side
    model.run_dir = Path(run_dir)
    arm, seed = side["arm"], side["seed"]
    key = f"{arm}_seed{seed}"
    entry = sets.setdefault(key, {"arm": arm, "seed": seed, "models": {}, "runs": []})
    entry["runs"].append(str(run_dir))
    for s in side["slopes"]:
        if s in entry["models"]:
            raise SystemExit(f"two runs for {key} at {s}")
        entry["models"][s] = model


def pc_stage0_from_independent(sets):
    """The first predictor-corrector stage (0.07 rad) is the independent model at 0.07 rad of the same seed."""
    for key, entry in sets.items():
        if entry["arm"] != "pc":
            continue
        ind = sets.get(f"independent_seed{entry['seed']}")
        if ind and SLOPE_ORDER[0] in ind["models"] and SLOPE_ORDER[0] not in entry["models"]:
            entry["models"][SLOPE_ORDER[0]] = ind["models"][SLOPE_ORDER[0]]
            entry["stage0_from"] = f"independent_seed{entry['seed']}"


def one_chart(entry) -> bool:
    return entry["arm"] in ("joint", "exact")


# ----------------------------------------------------------------------
# (i) Fit
# ----------------------------------------------------------------------


def _impacts(trajs):
    """Pre-impact states g of every held-out impact (one per cylinder visit)."""
    gs = []
    for t in trajs:
        s = t.states[:, 4]
        cyl = s > 0
        starts = np.where(cyl & ~np.concatenate([[False], cyl[:-1]]))[0]
        for i in starts:
            gs.append(t.states[i, :4])
    return np.array(gs)


def _angle(a, b):
    na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
    c = np.clip((a * b).sum(1) / (na * nb), -1.0, 1.0)
    return np.arccos(c), nb / na


def _jvp(model: LoadedModel, x: np.ndarray, v: np.ndarray, phi: float) -> np.ndarray:
    xt = torch.as_tensor(x, dtype=torch.float32)
    vt = torch.as_tensor(v, dtype=torch.float32)
    _, out = torch.autograd.functional.jvp(lambda inp: model.encoder_torch(inp, phi), (xt,), (vt,))
    return out.double().numpy()


def _stats(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "p95": None, "max": None, "n": 0}
    return {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "max": float(v.max()), "n": int(v.size)}


def fit_metrics(model: LoadedModel, label: str, data_dir: Path) -> dict:
    phi = SLOPE_BY_LABEL[label].phi
    trajs, meta = load_dataset(data_dir, label, "heldout")
    X = np.stack([t.states for t in trajs])                     # (N, T, 5)
    Z = model.encode(X, phi)
    Xr = model.decode(Z, phi)
    rec = np.linalg.norm(Xr - X, axis=-1).ravel()
    # Rollout.
    T = min(ROLLOUT_STEPS + 1, X.shape[1])
    times = torch.linspace(0.0, (T - 1) * model.cfg.tau, T)
    # Review fix: rtol 1e-7 is at float32 resolution, so the rollout integrates a double-precision copy of the field.
    func = _Func(copy.deepcopy(model.field(phi)).double())
    with torch.no_grad():
        zt = odeint(func, torch.as_tensor(Z[:, 0], dtype=torch.float64), times.double(), method="dopri5",
                    rtol=ROLLOUT_RTOL, atol=ROLLOUT_ATOL)
    zt = zt.transpose(0, 1).double().numpy()                    # (N, T, m)
    xh = model.decode(zt, phi)
    err = np.linalg.norm(xh - X[:, :T], axis=-1)
    lat = np.linalg.norm(zt - Z[:, :T], axis=-1)
    # Gluing gap and seam directions.
    g = _impacts(trajs)
    rg = np.array([reset_psi(x) for x in g])
    g0 = np.column_stack([g, np.zeros(len(g))]); g1 = np.column_stack([g, np.ones(len(g))])
    r0 = np.column_stack([rg, np.zeros(len(rg))])
    gap = np.linalg.norm(model.encode(g1, phi) - model.encode(r0, phi), axis=1)
    steps = np.linalg.norm(np.diff(Z, axis=1), axis=-1)
    s = X[:, :, 4]
    flow_edge = (s[:, :-1] == 0) & (s[:, 1:] == 0)
    med_step = float(np.median(steps[flow_edge])) if flow_edge.any() else float("nan")
    e_s = np.zeros((len(g), 5)); e_s[:, 4] = 1.0
    fg = np.array([vector_field_psi(x, phi) for x in g]); frg = np.array([vector_field_psi(x, phi) for x in rg])
    v_arc_in = _jvp(model, g0, np.column_stack([fg, np.zeros(len(g))]), phi)
    v_br_in = _jvp(model, g0, e_s, phi)
    v_br_out = _jvp(model, g1, e_s, phi)
    v_arc_out = _jvp(model, r0, np.column_stack([frg, np.zeros(len(g))]), phi)
    ang_in, ratio_in = _angle(v_arc_in, v_br_in)
    ang_out, ratio_out = _angle(v_arc_out, v_br_out)
    return {
        "n_heldout_trajectories": len(trajs),
        "heldout_sha256": meta["sha256_states_array"],
        "reconstruction": _stats(rec),
        "rollout_steps": T - 1,
        "rollout_rms_per_trajectory": _stats(np.sqrt((err ** 2).mean(axis=1))),
        "rollout_final_error": _stats(err[:, -1]),
        "rollout_latent_rms_per_trajectory": _stats(np.sqrt((lat ** 2).mean(axis=1))),
        "n_impacts": int(len(g)),
        "gluing_gap": _stats(gap),
        "median_latent_flow_step": med_step,
        "gluing_gap_relative_to_step": _stats(gap / med_step),
        "seam_angle_entry_rad": _stats(ang_in),
        "seam_angle_exit_rad": _stats(ang_out),
        "seam_speed_ratio_entry": _stats(ratio_in),
        "seam_speed_ratio_exit": _stats(ratio_out),
    }


class _Func(torch.nn.Module):
    def __init__(self, field):
        super().__init__()
        self.field = field

    def forward(self, t, z):
        return self.field(z)


def topo_field(model: LoadedModel, phi: float):
    return _Func(model.field(phi))


# ----------------------------------------------------------------------
# (ii) Chart consistency
# ----------------------------------------------------------------------


def chart_consistency(ma: LoadedModel, mb: LoadedModel, la: str, lb: str, data_dir: Path) -> dict:
    phia, phib = SLOPE_BY_LABEL[la].phi, SLOPE_BY_LABEL[lb].phi
    ta, _ = load_dataset(data_dir, la, "heldout")
    tb, _ = load_dataset(data_dir, lb, "heldout")
    trajs = ta[:CHART_TRAJ] + tb[:CHART_TRAJ]
    X = np.concatenate([t.states for t in trajs])
    Za = ma.encode(X, phia)
    Zb = mb.encode(X, phib)
    disp = np.linalg.norm(Zb - Za, axis=1)
    from scipy.spatial.distance import pdist
    d = pdist(Za); dp = pdist(Zb)
    consec = np.concatenate([np.linalg.norm(np.diff(ma.encode(t.states, phia), axis=0), axis=1) for t in trajs])
    rho = RHO_FACTOR * float(np.median(consec))
    out = {"slope_a": la, "slope_b": lb, "n_states": int(len(X)), "displacement": _stats(disp), "rho_star": rho}
    if np.all(dp == d):
        out.update({"identity": True})
    lc = e2c.linear_constants(d, dp, [rho, np.inf])
    out["at_rho_star"] = {"Lambda": lc[0][1], "lambda": lc[0][2], "s": lc[0][3], "c": lc[0][4], "pairs": lc[0][5]}
    out["all_pairs"] = {"Lambda": lc[1][1], "lambda": lc[1][2], "s": lc[1][3], "c": lc[1][4], "pairs": lc[1][5]}
    om = e2c.ExactModulus(d, dp)
    omp = e2c.ExactModulus(dp, d)
    out["omega"] = {str(r): float(om(r)) for r in MODULUS_RADII}
    out["omega_prime"] = {str(r): float(omp(r)) for r in MODULUS_RADII}
    return out


# ----------------------------------------------------------------------
# (iii) Topology
# ----------------------------------------------------------------------


def _encoder_for(entry, label):
    if entry["arm"] == "exact":
        return entry["models"]["*"]
    return entry["models"].get(label)


def pc_rule(entry, orbits) -> dict:
    """delta_PC: largest chart displacement on the exact-orbit inputs of consecutive slopes."""
    deltas = {}
    for a, b in zip(SLOPE_ORDER[:-1], SLOPE_ORDER[1:]):
        ma, mb = entry["models"].get(a), entry["models"].get(b)
        if ma is None or mb is None:
            continue
        xs = []
        for lab in (a, b):
            for kind in ("period1", "daughter"):
                orb = orbits.get((lab, kind))
                if orb is None:
                    continue
                for pc in topo.relaxed_samples(orb):
                    xs.append(pc["inputs"][::PC_RULE_SUBSAMPLE])
        X = np.concatenate(xs)
        # The exact-orbit inputs are psi states; each model reads them at its own slope.
        disp = np.linalg.norm(mb.encode(X, SLOPE_BY_LABEL[b].phi) - ma.encode(X, SLOPE_BY_LABEL[a].phi), axis=1)
        deltas[f"{a}->{b}"] = float(disp.max())
    return {"per_pair_max_displacement": deltas, "delta_PC": max(deltas.values()) if deltas else None}


def topology_for_set(name, entry, orbits, C_values, samples_per_stride, daughter_slopes, log) -> dict:
    res = {"set": name, "arm": entry["arm"], "C": {}}
    if entry["arm"] == "pc":
        res["pc_rule"] = pc_rule(entry, orbits)
    for C in C_values:
        cres = {"per_slope": {}, "shared": None}
        period1 = {}
        for lab in SLOPE_ORDER:
            enc = _encoder_for(entry, lab)
            if enc is None or (lab, "period1") not in orbits:
                continue
            period1[lab] = topo.build_lift(enc, orbits[(lab, "period1")], C,
                                           samples_per_stride=samples_per_stride)
        for lab in daughter_slopes:
            enc = _encoder_for(entry, lab)
            if enc is None or lab not in period1:
                continue
            t0 = time.time()
            try:
                l1 = period1[lab]
                # The tube depends on the period-1 lift only and is built before the daughter is encoded.
                tube = topo.build_tube(f"per_slope:{lab}", {lab: l1}, C)
                ld = topo.build_lift(enc, orbits[(lab, "daughter")], C, delta=l1.delta)
                r1 = topo.tube_analysis(l1, tube)
                rd = topo.tube_analysis(ld, tube)
                cres["per_slope"][lab] = {"tube": tube.info, "period1": _trim(r1), "daughter": rd,
                                          "period1_lift": l1.info, "daughter_lift": ld.info,
                                          "m": orbits[(lab, "daughter")].m, "seconds": time.time() - t0}
            except Exception as exc:  # noqa: BLE001
                cres["per_slope"][lab] = {"error": repr(exc)}
            log(f"  {name} C={C} {lab} per-slope done ({time.time() - t0:.1f} s)")
        use_shared = one_chart(entry)
        if entry["arm"] == "pc" and len(period1) == len(SLOPE_ORDER):
            use_shared = None  # decided after w_shared is known
        if (use_shared or use_shared is None) and len(period1) == len(SLOPE_ORDER):
            t0 = time.time()
            tube = topo.build_tube("shared", period1, C)
            sh = {"tube": tube.info, "period1": {}, "daughter": {}}
            if use_shared is None:
                dpc = res["pc_rule"]["delta_PC"]
                rule_ok = dpc is not None and dpc <= PC_SHARED_FRACTION * tube.w
                sh["pc_rule"] = {"delta_PC": dpc, "w_shared": tube.w, "threshold": PC_SHARED_FRACTION * tube.w,
                                 "shared_tube_used": bool(rule_ok)}
                use_shared = rule_ok
            if use_shared:
                for lab, l1 in period1.items():
                    sh["period1"][lab] = _trim(topo.tube_analysis(l1, tube))
                for lab in daughter_slopes:
                    ps = cres["per_slope"].get(lab, {})
                    if "error" in ps or lab not in period1:
                        continue
                    enc = _encoder_for(entry, lab)
                    ld = topo.build_lift(enc, orbits[(lab, "daughter")], C, delta=period1[lab].delta)
                    sh["daughter"][lab] = topo.tube_analysis(ld, tube)
            sh["seconds"] = time.time() - t0
            cres["shared"] = sh
            log(f"  {name} C={C} shared done ({time.time() - t0:.1f} s)")
        res["C"][str(C)] = cres
    return res


def _trim(r):
    keys = ("integer_class", "winding", "contained", "sup_distance_to_core", "h", "gcd_events", "F2_threshold",
            "cocycle_condition_holds", "max_abs_theta_edges")
    return {k: r.get(k) for k in keys}


def index_at_bound(rd: dict):
    """g at t = h: the last gcd event at or below h, 0 if none (no cycle yet), None if the scan stopped below h."""
    if rd.get("radius_scanned") is not None and rd["radius_scanned"] < rd["h"] and rd.get("stopped") != "g = 1":
        return None
    g = 0
    for e in rd["gcd_events"]:
        if e["t"] <= rd["h"]:
            g = e["g"]
    return g


def stages_resolved(rd: dict) -> list:
    """Index stages g observed at thresholds t >= h (decision 7: only these are stated)."""
    h = rd["h"]
    ev = rd["gcd_events"]
    out = []
    g_at_h = None
    for e in ev:
        if e["t"] <= h:
            g_at_h = e["g"]
    if g_at_h is not None:
        out.append({"g": g_at_h, "from_t": h, "note": "index at the bound (born at or below h)"})
    for e in ev:
        if e["t"] > h:
            out.append({"g": e["g"], "from_t": e["t"]})
    return out


def topology_rows(topo_res, exact_ref):
    rows = []
    for name, res in topo_res.items():
        for C, cres in res["C"].items():
            blocks = [("per_slope", lab, v) for lab, v in cres["per_slope"].items()]
            if cres.get("shared") and cres["shared"].get("daughter"):
                blocks += [("shared", lab, {"daughter": v, "tube": cres["shared"]["tube"]})
                           for lab, v in cres["shared"]["daughter"].items()]
            for tube_kind, lab, v in blocks:
                if "error" in v:
                    rows.append({"set": name, "C": C, "tube": tube_kind, "slope": lab, "error": v["error"]})
                    continue
                rd = v["daughter"]
                m = orbit_m(lab)
                h = rd["h"]
                row = {
                    "set": name, "arm": res["arm"], "C": C, "tube": tube_kind, "slope": lab, "m": m,
                    "contained": rd["contained"], "fraction_contained": rd["fraction_contained"],
                    "sup_distance_to_core": rd["sup_distance_to_core"], "sup_attained_at_kind": rd["sup_attained_at_kind"],
                    "sup_distance_arc_and_bridge_only": rd["sup_distance_to_core_arc_and_bridge_only"],
                    "tube_R": rd["tube_R"],
                    "tube_t_max": rd["tube_t_max"], "cocycle_condition_holds": rd["cocycle_condition_holds"],
                    "max_abs_theta_edges": rd["max_abs_theta_edges"],
                    "tube_status": ("contained" if rd["contained"] else
                                    ("outside R, cocycle condition holds on all edges used" if rd["cocycle_condition_holds"]
                                     else "outside R, cocycle condition fails")),
                    "h": h, "offset_bound_h_over_2": h / 2, "h_flow": rd["h_flow"], "gap_max": rd["gap_max"],
                    "delta": rd["delta"], "integer_class": rd["integer_class"], "class_ratio_to_m": rd["integer_class"] / m,
                    "winding_rounding_error": rd["winding_rounding_error"],
                }
                row["max_abs_theta_consecutive"] = rd["max_abs_theta_consecutive"]
                row["consecutive_edges_above_t_max"] = rd["consecutive_edges_above_t_max"]
                # Review addition: the winding is the class of the closed loop only if every consecutive edge is a
                # Rips edge of the analysis (length below t_max) on which the cocycle condition holds.
                row["integer_class_status"] = (
                    "consecutive edges below t_max, cocycle condition holds"
                    if rd["consecutive_edges_above_t_max"] == 0 and rd["max_abs_theta_consecutive"] < 1.0 / 3.0
                    else "not valid: a consecutive edge is longer than t_max or has |theta| >= 1/3")
                g_h = index_at_bound(rd)
                row["index_at_bound"] = g_h
                for fld in ["F3", "F43", "F2"]:
                    t = rd.get(f"{fld}_threshold")
                    p = int(fld[1:])
                    row[f"{fld}_threshold_t"] = t
                    row[f"{fld}_offset_radius"] = None if t is None else t / 2
                    row[f"{fld}_category"] = topo.categorize(t, h)
                    # Review addition: the rank at t = h (offset radius h/2). A threshold below h is (b-cloud) as an
                    # onset, but "rank 1 at every t >= h" is then a statement at the bound, category (a).
                    row[f"{fld}_rank_at_bound"] = None if g_h is None else int(g_h != 0 and g_h % p != 0)
                row["min_odd_lag_separation"] = rd["min_odd_lag_separation"]
                row["F2_over_min_odd_separation"] = (None if rd["F2_threshold"] is None or not rd["min_odd_lag_separation"]
                                                     else rd["F2_threshold"] / rd["min_odd_lag_separation"])
                seps = rd["strand_separation_by_lag_class"]
                row["strand_separations"] = json.dumps(seps)
                row["separations_above_h"] = json.dumps({k: s >= h for k, s in seps.items()})
                row["gcd_events"] = json.dumps([(e["t"], e["g"]) for e in rd["gcd_events"]])
                row["stages_resolved"] = json.dumps([(s["g"], s["from_t"]) for s in stages_resolved(rd)])
                L1 = v.get("period1_lift", {}).get("length") if tube_kind == "per_slope" else None
                row["period1_length"] = L1
                row["F2_over_L1"] = None if (L1 is None or rd["F2_threshold"] is None) else rd["F2_threshold"] / L1
                ref = (exact_ref or {}).get((C, lab))
                if ref is not None and row["F2_over_L1"] is not None and ref.get("F2_over_L1"):
                    row["F2_over_L1_relative_to_exact"] = row["F2_over_L1"] / ref["F2_over_L1"]
                rows.append(row)
    return rows


def orbit_m(lab):
    return {"phi_1": 2, "phi_2": 4, "phi_3": 8}[lab]


# ----------------------------------------------------------------------
# (iv) Compute
# ----------------------------------------------------------------------


def compute_rows(sets):
    rows = []
    seen = set()
    for name, entry in sets.items():
        for lab, model in entry["models"].items():
            side = getattr(model, "sidecar", None)
            if side is None or (name, str(model.path)) in seen:
                continue
            seen.add((name, str(model.path)))
            # Review fix: the arm is the set's arm. The 0.07 rad stage of a pc set is the independent run of the
            # same seed (trained_as = independent); it counts once for each arm that uses it, as the note says.
            rows.append({"set": name, "arm": entry["arm"], "trained_as": side["arm"], "seed": side["seed"],
                         "slopes": ",".join(side["slopes"]),
                         "device": side["device"], "device_name": side.get("device_name"),
                         "steps": side.get("steps_done"), "wall_seconds": side.get("wall_seconds"),
                         "process_cpu_seconds": side.get("process_cpu_seconds"),
                         "torch_threads": side.get("torch_threads"), "run_dir": str(model.run_dir)})
    return rows


def archived_compute_rows():
    rows = []
    for lab in SLOPE_ORDER:
        spec = SLOPE_BY_LABEL[lab]
        d = CODE_ROOT / "chyll_v2" / "runs" / spec.archived_run
        recs = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines() if x.strip()]
        cfg = json.loads((d / "config.json").read_text())
        rows.append({"set": "archived", "arm": "archived", "seed": cfg["seed"], "slopes": lab,
                     "device": cfg["device"], "steps_logged_last": recs[-1]["step"],
                     "wall_seconds_at_last_log": recs[-1]["elapsed"],
                     "note": "trained on another machine (Mac, 2026-05); elapsed of the last log record"})
    return rows


# ----------------------------------------------------------------------


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def flatten(prefix, d, out):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flatten(key + ".", v, out)
        else:
            out[key] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, action="append", default=[])
    ap.add_argument("--archived", type=str, default="", help="comma-separated slope labels, or 'all'")
    ap.add_argument("--exact", action="store_true", help="include the exact-suspension reference (topology)")
    ap.add_argument("--parts", type=str, default="fit,chart,topology,compute")
    ap.add_argument("--slopes", type=str, default=",".join(SLOPE_ORDER), help="slopes for fit and chart parts")
    ap.add_argument("--daughter-slopes", type=str, default=",".join(DAUGHTER_SLOPES))
    ap.add_argument("--C-values", type=str, default=",".join(str(c) for c in C_VALUES))
    ap.add_argument("--samples-per-stride", type=int, default=topo.SAMPLES_PER_STRIDE,
                    help=f"testing only (default {topo.SAMPLES_PER_STRIDE})")
    args = ap.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} exists and is not empty")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    sets = discover_runs(args.runs_root) if args.runs_root else {}
    for rd in args.run_dir:
        add_run(sets, rd)
    pc_stage0_from_independent(sets)
    archived = list(SLOPE_ORDER) if args.archived == "all" else [s for s in args.archived.split(",") if s]
    if archived:
        sets["archived"] = {"arm": "archived", "seed": 0, "models": {s: load_archived(s) for s in archived}}
    if args.exact:
        sets["exact"] = {"arm": "exact", "seed": None, "models": {"*": topo.ExactSuspension()}}
    parts = set(args.parts.split(","))
    slopes = [s for s in args.slopes.split(",") if s]
    log(f"[analyze] sets: { {k: sorted(v['models']) for k, v in sets.items()} }")
    out = {"sets": {k: {"arm": v["arm"], "seed": v["seed"], "slopes": sorted(v["models"]),
                        "models": {s: (str(m.path) if hasattr(m, "path") else m.name) for s, m in v["models"].items()},
                        "model_sha256": {s: getattr(m, "sha256", None) for s, m in v["models"].items()},
                        "stage0_from": v.get("stage0_from")} for k, v in sets.items()},
           "rules": {"ROLLOUT_STEPS": ROLLOUT_STEPS, "ROLLOUT_RTOL": ROLLOUT_RTOL, "CHART_TRAJ": CHART_TRAJ,
                     "RHO_FACTOR": RHO_FACTOR, "MODULUS_RADII": MODULUS_RADII, "C_VALUES": args.C_values,
                     "SAMPLES_PER_STRIDE": args.samples_per_stride, "TUBE_R_FRACTION": topo.TUBE_R_FRACTION,
                     "TUBE_T_FRACTION": topo.TUBE_T_FRACTION, "PC_SHARED_FRACTION": PC_SHARED_FRACTION,
                     "ODD_PRIMES": topo.ODD_PRIMES}}
    if "fit" in parts:
        rows = []
        for name, entry in sets.items():
            if entry["arm"] == "exact":
                continue
            for lab in slopes:
                m = entry["models"].get(lab)
                if m is None:
                    continue
                t0 = time.time()
                r = fit_metrics(m, lab, args.data_dir)
                rows.append(flatten("", {"set": name, "arm": entry["arm"], "seed": entry["seed"], "slope": lab, **r}, {}))
                log(f"[fit] {name} {lab} ({time.time() - t0:.1f} s)")
        write_csv(args.out_dir / "fit.csv", rows)
        out["fit"] = rows
    if "chart" in parts:
        rows = []
        for name, entry in sets.items():
            if entry["arm"] == "exact":
                continue
            for a, b in zip(SLOPE_ORDER[:-1], SLOPE_ORDER[1:]):
                if a in slopes and b in slopes and a in entry["models"] and b in entry["models"]:
                    r = chart_consistency(entry["models"][a], entry["models"][b], a, b, args.data_dir)
                    rows.append(flatten("", {"set": name, "arm": entry["arm"], "seed": entry["seed"], **r}, {}))
                    log(f"[chart] {name} {a}->{b}")
        write_csv(args.out_dir / "chart_consistency.csv", rows)
        out["chart"] = rows
    if "topology" in parts:
        orbits = topo.load_orbits()
        out["orbit_checks"] = {f"{k[0]}:{k[1]}": v.checks for k, v in orbits.items()}
        C_values = [float(c) for c in args.C_values.split(",") if c]
        dslopes = [s for s in args.daughter_slopes.split(",") if s]
        topo_res = {}
        order = sorted(sets, key=lambda k: (k != "exact", k))
        for name in order:
            t0 = time.time()
            topo_res[name] = topology_for_set(name, sets[name], orbits, C_values, args.samples_per_stride, dslopes, log)
            log(f"[topology] {name} ({time.time() - t0:.1f} s)")
        exact_ref = {}
        if "exact" in topo_res:
            for C, cres in topo_res["exact"]["C"].items():
                for lab, v in cres["per_slope"].items():
                    if "error" not in v and v["daughter"]["F2_threshold"] is not None:
                        exact_ref[(C, lab)] = {"F2_over_L1": v["daughter"]["F2_threshold"] / v["period1_lift"]["length"]}
        rows = topology_rows(topo_res, exact_ref)
        write_csv(args.out_dir / "topology.csv", rows)
        (args.out_dir / "topology.json").write_text(json.dumps(topo_res, indent=1, default=str) + "\n")
        out["topology_rows"] = rows
    if "compute" in parts:
        rows = compute_rows(sets) + archived_compute_rows()
        write_csv(args.out_dir / "compute.csv", rows)
        per_arm = {}
        for r in rows:
            if r["arm"] == "archived":
                continue
            a = per_arm.setdefault((r["arm"], r["seed"]), {"wall_seconds": 0.0, "steps": 0, "runs": 0, "devices": set()})
            a["wall_seconds"] += r["wall_seconds"] or 0.0
            a["steps"] += r["steps"] or 0
            a["runs"] += 1
            a["devices"].add(r["device"])
        out["compute_per_arm_and_seed"] = [{"arm": k[0], "seed": k[1], **{kk: (sorted(vv) if isinstance(vv, set) else vv) for kk, vv in v.items()}}
                                           for k, v in sorted(per_arm.items(), key=lambda x: (x[0][0], str(x[0][1])))]
    out["log"] = log_lines
    (args.out_dir / "analysis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    log(f"[analyze] wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
