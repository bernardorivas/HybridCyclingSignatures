"""Check that slope-relative angles make the compass-gait guard and reset slope independent.

Claim under test (Example 3 training comparison, 2026-11-18). With psi_i = theta_i + phi for both leg angles and the velocities unchanged, the guard theta_ns + theta_s + 2 phi = 0 becomes psi_ns + psi_s = 0, the side condition theta_ns - theta_s > 0.01 becomes psi_ns - psi_s > 0.01, the impact map (leg swap plus a velocity map that depends only on the inter-leg angle) is the same map for every slope, and only the gravity vector of the swing-phase field depends on phi, through sin(psi_i - phi).

Parts (all written under --out-dir):
  1. symbolic.json, symbolic_formulas.txt: sympy proof with symbolic physical parameters.
  2. code_vs_formula.json: the sympy formulas against the code of chyll_v2 (CompassGait) and period_doubling/compass.py on random states, and the two codebases against each other.
  3. random_state_checks.csv: reset, guard, side condition and field difference across all slope pairs, evaluated with the code itself.
  4. semiflow_conjugacy.csv: chyll_v2 tau-semiflow trajectories (s coordinate, gluing and seam masks) simulated in theta at each slope against a psi-native subclass.
  5. archive_checks.csv, fixed_points_psi.csv: stored jump pairs of period_doubling/data*/compass_gait/*.npz, the E4 exact orbits, and the chyll_v2 slope-config initial-condition records, transformed to psi.
  6. period1_orbits_psi.csv, period1_0p07rad.json: the E4 period-1 orbits in psi, plus a Newton period-1 orbit at phi = 0.07 rad (the canonical training slope, absent from E4).

Nothing outside --out-dir is written. Run single-threaded on the CPU.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
for extra in (CODE_ROOT, CODE_ROOT / "period_doubling", CODE_ROOT / "experiments_planned"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from chyll_v2.chyll_v2.data import identify_gluing_bool, identify_seam_bool  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait, _limit_cycle_ic  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait_slope_configs import GOSWAMI_COMPASS_SLOPE_CONFIGS  # noqa: E402
import compass as pd_compass  # noqa: E402  (period_doubling/compass.py)

SLOPES = {
    "0.07rad": 0.07,
    "4.00deg": math.radians(4.00),
    "4.75deg": math.radians(4.75),
    "5.00deg": math.radians(5.00),
    "5.02deg": math.radians(5.02),
    "5.20deg": math.radians(5.20),
}
SHIFT = np.array([1.0, 1.0, 0.0, 0.0])
E4_ORBITS = CODE_ROOT / "experiments_planned/outputs/period_family_common_tube_2026-11-17/orbits"


def to_psi(x, phi):
    return np.asarray(x, dtype=np.float64) + phi * SHIFT


def to_theta(y, phi):
    return np.asarray(y, dtype=np.float64) - phi * SHIFT


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def jdefault(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (complex, np.complexfloating)):
        return [float(np.real(v)), float(np.imag(v))]
    raise TypeError(type(v))


# ----------------------------------------------------------------------------
# Part 1: symbolic
# ----------------------------------------------------------------------------


def symbolic_part(out_dir: Path) -> dict:
    import sympy as sp

    pns, ps, dns, ds = sp.symbols("psi_ns psi_s dpsi_ns dpsi_s", real=True)
    phi, phi1, phi2 = sp.symbols("phi phi_1 phi_2", real=True)
    m, mH, a, b, l, g = sp.symbols("m m_H a b l g", positive=True)

    def theta_of(p):
        return pns - p, ps - p

    # Code formulas, written in theta, then evaluated at theta = psi - phi.
    def matrices(th_ns, th_s, dth_ns, dth_s):
        M = sp.Matrix([[m * b**2, -m * l * b * sp.cos(th_s - th_ns)],
                       [-m * l * b * sp.cos(th_s - th_ns), (mH + m) * l**2 + m * a**2]])
        N = sp.Matrix([[0, m * l * b * sp.sin(th_s - th_ns) * dth_s],
                       [-m * l * b * sp.sin(th_s - th_ns) * dth_ns, 0]])
        G = sp.Matrix([m * b * g * sp.sin(th_ns), -(mH * l + m * a + m * l) * g * sp.sin(th_s)])
        return M, N, G

    def guard(th_ns, th_s, p):
        return th_ns + th_s + 2 * p

    def reset_theta(th_ns, th_s, dth_ns, dth_s):
        alpha = (th_s - th_ns) / 2
        c = sp.cos(2 * alpha)
        Qm = sp.Matrix([[-m * a * b, (mH * l**2 + 2 * m * a * l) * c - m * a * b], [0, -m * a * b]])
        Qp = sp.Matrix([[m * b * (b - l * c), m * l * (l - b * c) + mH * l**2 + m * a**2],
                        [m * b**2, -m * b * l * c]])
        dq = Qp.LUsolve(Qm * sp.Matrix([dth_ns, dth_s]))
        return sp.Matrix([th_s, th_ns, dq[0], dq[1]])

    th_ns, th_s = theta_of(phi)
    res = {}

    g_psi = sp.simplify(guard(th_ns, th_s, phi))
    res["guard_in_psi"] = str(g_psi)
    res["guard_in_psi_equals_psi_ns_plus_psi_s"] = bool(sp.simplify(g_psi - (pns + ps)) == 0)
    side = sp.simplify(th_ns - th_s)
    res["side_condition_lhs_in_psi"] = str(side)
    res["side_condition_slope_free"] = bool(sp.diff(side, phi) == 0)
    # Guard direction: d/dt of the guard function along the flow.
    res["guard_time_derivative_in_psi"] = str(sp.simplify(sp.diff(g_psi, pns) * dns + sp.diff(g_psi, ps) * ds))

    M, N, G = matrices(th_ns, th_s, dns, ds)
    res["M_dphi_zero"] = bool(sp.simplify(sp.diff(M, phi)) == sp.zeros(2, 2))
    res["N_dphi_zero"] = bool(sp.simplify(sp.diff(N, phi)) == sp.zeros(2, 2))
    res["G_dphi"] = str(sp.simplify(sp.diff(G, phi)).T)
    res["G_dphi_nonzero"] = bool(sp.simplify(sp.diff(G, phi)) != sp.zeros(2, 1))
    res["M_in_psi"] = str(sp.simplify(M))
    res["N_in_psi"] = str(sp.simplify(N))
    res["G_in_psi"] = str(sp.simplify(G).T)

    # Reset in psi: shift angles back to theta, apply the theta map, shift forward.
    R_th = reset_theta(th_ns, th_s, dns, ds)
    R_psi = sp.Matrix([R_th[0] + phi, R_th[1] + phi, R_th[2], R_th[3]])
    R_psi_s = sp.simplify(R_psi)
    res["reset_in_psi"] = [str(e) for e in R_psi_s]
    res["reset_dphi_zero"] = bool(sp.simplify(sp.diff(R_psi_s, phi)) == sp.zeros(4, 1))
    # The theta-formula applied directly to psi gives the same map.
    R_direct = reset_theta(pns, ps, dns, ds)
    res["reset_psi_equals_theta_formula_on_psi"] = bool(sp.simplify(R_psi_s - R_direct) == sp.zeros(4, 1))
    # The reset maps the guard surface to itself and flips the side condition.
    on_guard = {ps: -pns}
    res["reset_preserves_guard_surface"] = bool(sp.simplify((R_psi_s[0] + R_psi_s[1]).subs(on_guard)) == 0)
    # Side quantity after the reset is minus the side quantity before it.
    res["reset_flips_side_condition"] = bool(sp.simplify(R_psi_s[0] - R_psi_s[1] + (pns - ps)) == 0)

    # Swing-phase field in psi and the difference between two slopes.
    def field(p):
        t_ns, t_s = theta_of(p)
        Mp, Np, Gp = matrices(t_ns, t_s, dns, ds)
        dq = sp.Matrix([dns, ds])
        acc = -Mp.LUsolve(Np * dq + Gp)
        return sp.Matrix([dns, ds, acc[0], acc[1]]), Mp, Gp

    f1, M1, G1 = field(phi1)
    f2, _, G2 = field(phi2)
    pred = sp.Matrix([0, 0]).col_join(-M1.LUsolve(G1 - G2))
    res["field_difference_equals_gravity_difference"] = bool(sp.simplify(f1 - f2 - pred) == sp.zeros(4, 1))
    res["field_difference_velocity_rows_zero"] = bool(sp.simplify((f1 - f2)[:2, 0]) == sp.zeros(2, 1))
    # Slope derivative of the field: [0, 0, -M^{-1} dG/dphi].
    fphi, Mphi, Gphi = field(phi)
    res["field_dphi_equals_minus_Minv_dGdphi"] = bool(
        sp.simplify(sp.diff(fphi, phi) - sp.Matrix([0, 0]).col_join(-Mphi.LUsolve(sp.diff(Gphi, phi)))) == sp.zeros(4, 1))

    lines = [
        "Compass gait in slope-relative angles psi_i = theta_i + phi (velocities unchanged).",
        "Symbols: m (leg mass), m_H (hip mass), a, b, l, g kept symbolic.",
        "",
        f"guard g(psi) = {res['guard_in_psi']}",
        f"side condition: {res['side_condition_lhs_in_psi']} > 0.01",
        f"guard derivative along the flow: {res['guard_time_derivative_in_psi']} (crossing direction -1 as in the code)",
        f"M(psi) = {res['M_in_psi']}",
        f"N(psi, dpsi) = {res['N_in_psi']}",
        f"G(psi; phi) = {res['G_in_psi']}",
        f"dG/dphi = {res['G_dphi']}",
        "reset R(psi) components:",
    ] + [f"  {e}" for e in res["reset_in_psi"]] + [
        "",
        "boolean checks:",
    ] + [f"  {k} = {v}" for k, v in res.items() if isinstance(v, bool)]
    (out_dir / "symbolic_formulas.txt").write_text("\n".join(lines) + "\n")
    with open(out_dir / "symbolic.json", "w") as fh:
        json.dump(res, fh, indent=1)
    return res


# ----------------------------------------------------------------------------
# Parts 2 and 3: code against formulas, random states across slopes
# ----------------------------------------------------------------------------


PARAMS = dict(m=5.0, m_H=10.0, l=1.0, a=0.5, b=0.5, g=9.81)


def gravity_psi(y, phi):
    p = PARAMS
    return np.array([p["m"] * p["b"] * p["g"] * math.sin(y[0] - phi),
                     -(p["m_H"] * p["l"] + p["m"] * p["a"] + p["m"] * p["l"]) * p["g"] * math.sin(y[1] - phi)])


def chyll_field_psi(sys_by_phi, y, phi):
    """psi-field = theta-field of the code at theta = psi - phi (the shift has identity Jacobian)."""
    return sys_by_phi[phi].base_vector_field(to_theta(y, phi))


def chyll_reset_psi(sys_by_phi, y, phi):
    return to_psi(sys_by_phi[phi].reset_map(to_theta(y, phi)), phi)


def pd_reset_psi(y, phi):
    return to_psi(pd_compass._reset_map(to_theta(y, phi), phi), phi)


def pd_field_psi(y, phi):
    return pd_compass._vector_field(0.0, to_theta(y, phi), phi)


def chyll_guard_psi(sys_by_phi, y, phi):
    return sys_by_phi[phi].is_guard_hit(0.0, to_theta(y, phi))


def random_states(rng, n):
    gen = np.column_stack([rng.uniform(-0.6, 0.6, n), rng.uniform(-0.6, 0.6, n),
                           rng.uniform(-3.0, 3.0, n), rng.uniform(-3.0, 3.0, n)])
    u = rng.uniform(0.006, 0.6, n)  # pre-impact guard states: psi_ns = -psi_s = u > 0.005
    guard = np.column_stack([u, -u, rng.uniform(-3.0, 3.0, n), rng.uniform(-3.0, 3.0, n)])
    return {"generic": gen, "guard": guard}


def code_vs_formula(out_dir: Path, states: dict, sys_by_phi: dict) -> dict:
    """Lambdified sympy formulas against both codebases, at every slope."""
    import sympy as sp

    pns, ps, dns, ds, phi = sp.symbols("psi_ns psi_s dpsi_ns dpsi_s phi", real=True)
    p = PARAMS
    c = sp.cos(ps - pns)
    M = sp.Matrix([[p["m"] * p["b"] ** 2, -p["m"] * p["l"] * p["b"] * c],
                   [-p["m"] * p["l"] * p["b"] * c, (p["m_H"] + p["m"]) * p["l"] ** 2 + p["m"] * p["a"] ** 2]])
    N = sp.Matrix([[0, p["m"] * p["l"] * p["b"] * sp.sin(ps - pns) * ds],
                   [-p["m"] * p["l"] * p["b"] * sp.sin(ps - pns) * dns, 0]])
    G = sp.Matrix([p["m"] * p["b"] * p["g"] * sp.sin(pns - phi),
                   -(p["m_H"] * p["l"] + p["m"] * p["a"] + p["m"] * p["l"]) * p["g"] * sp.sin(ps - phi)])
    acc = -M.LUsolve(N * sp.Matrix([dns, ds]) + G)
    f_lam = sp.lambdify((pns, ps, dns, ds, phi), [dns, ds, acc[0], acc[1]], "math")
    Qm = sp.Matrix([[-p["m"] * p["a"] * p["b"], (p["m_H"] * p["l"] ** 2 + 2 * p["m"] * p["a"] * p["l"]) * c - p["m"] * p["a"] * p["b"]],
                    [0, -p["m"] * p["a"] * p["b"]]])
    Qp = sp.Matrix([[p["m"] * p["b"] * (p["b"] - p["l"] * c), p["m"] * p["l"] * (p["l"] - p["b"] * c) + p["m_H"] * p["l"] ** 2 + p["m"] * p["a"] ** 2],
                    [p["m"] * p["b"] ** 2, -p["m"] * p["b"] * p["l"] * c]])
    dq = Qp.LUsolve(Qm * sp.Matrix([dns, ds]))
    r_lam = sp.lambdify((pns, ps, dns, ds), [ps, pns, dq[0], dq[1]], "math")

    out = {}
    for label, phi_v in SLOPES.items():
        e = {"field_formula_vs_chyll": 0.0, "field_formula_vs_pd": 0.0, "field_chyll_vs_pd": 0.0,
             "reset_formula_vs_chyll": 0.0, "reset_formula_vs_pd": 0.0, "reset_chyll_vs_pd": 0.0}
        for arr in states.values():
            for y in arr:
                ff = np.array(f_lam(*y, phi_v))
                fc = chyll_field_psi(sys_by_phi, y, phi_v)
                fp = pd_field_psi(y, phi_v)
                rf = np.array(r_lam(*y))
                rc = chyll_reset_psi(sys_by_phi, y, phi_v)
                rp = pd_reset_psi(y, phi_v)
                e["field_formula_vs_chyll"] = max(e["field_formula_vs_chyll"], float(np.max(np.abs(ff - fc))))
                e["field_formula_vs_pd"] = max(e["field_formula_vs_pd"], float(np.max(np.abs(ff - fp))))
                e["field_chyll_vs_pd"] = max(e["field_chyll_vs_pd"], float(np.max(np.abs(fc - fp))))
                e["reset_formula_vs_chyll"] = max(e["reset_formula_vs_chyll"], float(np.max(np.abs(rf - rc))))
                e["reset_formula_vs_pd"] = max(e["reset_formula_vs_pd"], float(np.max(np.abs(rf - rp))))
                e["reset_chyll_vs_pd"] = max(e["reset_chyll_vs_pd"], float(np.max(np.abs(rc - rp))))
        out[label] = e
    with open(out_dir / "code_vs_formula.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def random_state_checks(out_dir: Path, states: dict, sys_by_phi: dict) -> list[dict]:
    rows = []
    labels = list(SLOPES)
    for kind, arr in states.items():
        n = arr.shape[0]
        # per-slope quantities
        resets = {}
        guards = {}
        sides = {}
        fields = {}
        mats = {}
        for lab in labels:
            ph = SLOPES[lab]
            resets[lab] = np.array([chyll_reset_psi(sys_by_phi, y, ph) for y in arr])
            guards[lab] = np.array([chyll_guard_psi(sys_by_phi, y, ph) for y in arr])
            th = arr - ph * SHIFT
            sides[lab] = (th[:, 0] - th[:, 1]) > 0.01
            fields[lab] = np.array([chyll_field_psi(sys_by_phi, y, ph) for y in arr])
            mats[lab] = [sys_by_phi[ph]._get_matrices(t[:2], t[2:]) for t in th]
        psi_side = (arr[:, 0] - arr[:, 1]) > 0.01
        psi_guard = np.where(psi_side, arr[:, 0] + arr[:, 1], 1.0)
        reset_direct = np.array([sys_by_phi[SLOPES["0.07rad"]].reset_map(y) for y in arr])  # theta formula applied to psi
        for lab in labels:
            ph = SLOPES[lab]
            rows.append({
                "states": kind, "n": n, "slope_a": lab, "slope_b": "psi_formula",
                "reset_max_abs_diff": float(np.max(np.abs(resets[lab] - reset_direct))),
                "guard_max_abs_diff": float(np.max(np.abs(guards[lab] - psi_guard))),
                "side_condition_mismatches": int(np.sum(sides[lab] != psi_side)),
                "field_rows01_max_abs_diff": "",
                "M_max_abs_diff": "", "N_max_abs_diff": "",
                "field_minus_gravity_prediction_max_abs": "",
                "field_difference_max_abs": "",
            })
        for la, lb in itertools.combinations(labels, 2):
            pa, pb = SLOPES[la], SLOPES[lb]
            dM = max(float(np.max(np.abs(mats[la][i][0] - mats[lb][i][0]))) for i in range(n))
            dN = max(float(np.max(np.abs(mats[la][i][1] - mats[lb][i][1]))) for i in range(n))
            df = fields[la] - fields[lb]
            pred = np.zeros_like(df)
            for i, y in enumerate(arr):
                M_a = mats[la][i][0]
                pred[i, 2:] = -np.linalg.solve(M_a, gravity_psi(y, pa) - gravity_psi(y, pb))
            rows.append({
                "states": kind, "n": n, "slope_a": la, "slope_b": lb,
                "reset_max_abs_diff": float(np.max(np.abs(resets[la] - resets[lb]))),
                "guard_max_abs_diff": float(np.max(np.abs(guards[la] - guards[lb]))),
                "side_condition_mismatches": int(np.sum(sides[la] != sides[lb])),
                "field_rows01_max_abs_diff": float(np.max(np.abs(df[:, :2]))),
                "M_max_abs_diff": dM, "N_max_abs_diff": dN,
                "field_minus_gravity_prediction_max_abs": float(np.max(np.abs(df - pred))),
                "field_difference_max_abs": float(np.max(np.abs(df))),
            })
    write_csv(out_dir / "random_state_checks.csv", rows)
    return rows


# ----------------------------------------------------------------------------
# Part 4: chyll_v2 tau-semiflow in theta against a psi-native system
# ----------------------------------------------------------------------------


class CompassGaitPsi(CompassGait):
    """psi-native compass gait: guard psi_ns + psi_s, the code's reset applied to psi as is, gravity sin(psi - phi)."""

    def base_vector_field(self, y):
        q, dq = y[:2], y[2:]
        M, N, _ = self._get_matrices(q, dq)  # M and N see only q_s - q_ns
        Gv = np.array([self.m * self.b * self.g * np.sin(q[0] - self.phi),
                       -(self.m_H * self.l + self.m * self.a + self.m * self.l) * self.g * np.sin(q[1] - self.phi)])
        ddq = np.linalg.solve(M, -(N @ dq + Gv))
        return np.array([dq[0], dq[1], ddq[0], ddq[1]])

    def is_guard_hit(self, t, y):
        if y[0] - y[1] > 0.01:
            return y[0] + y[1]
        return 1.0
    # reset_map inherited unchanged: it is applied to psi directly.


def ic_for_slope(label: str) -> np.ndarray:
    ph = SLOPES[label]
    if label == "0.07rad":
        return _limit_cycle_ic(0.07)
    if label == "4.00deg":
        return np.array(pd_compass.COMPASS_REGIMES["period1"].ic)
    key = {"4.75deg": "phi_1", "5.00deg": "phi_2", "5.02deg": "phi_3"}.get(label)
    if key is not None:
        return np.array(GOSWAMI_COMPASS_SLOPE_CONFIGS[key].fixed_points[0])
    assert label == "5.20deg"
    return np.array(pd_compass.COMPASS_REGIMES["chaos"].ic)


def semiflow_conjugacy(out_dir: Path, n_steps: int, n_traj: int, tau: float, seed: int,
                       tolerances=((1e-8, 1e-10), (1e-12, 1e-14))) -> list[dict]:
    """chyll_v2 defaults are rtol 1e-8, atol 1e-10. The error norm of solve_ivp scales with |y|, which differs between theta and psi, so step sequences differ and agreement is expected only to the tolerance level: the tight pair checks that the difference shrinks with it."""
    rows = []
    for (rtol, atol), lab in itertools.product(tolerances, SLOPES):
        ph = SLOPES[lab]
        rng = np.random.default_rng(seed)
        sys_th = CompassGait(phi=ph)
        sys_ps = CompassGaitPsi(phi=ph)
        base = ic_for_slope(lab)
        for k in range(n_traj):
            x0 = base + (rng.normal(0.0, 0.002, 4) if k > 0 else 0.0)
            x0_aug = np.concatenate([x0, [0.0]])
            y0_aug = np.concatenate([to_psi(x0, ph), [0.0]])
            t0 = time.time()
            tr_th = sys_th.generate_trajectory(x0_aug, tau=tau, n_steps=n_steps, rtol=rtol, atol=atol)
            tr_ps = sys_ps.generate_trajectory(y0_aug, tau=tau, n_steps=n_steps, rtol=rtol, atol=atol)
            el = time.time() - t0
            th_as_psi = tr_th.states.copy()
            th_as_psi[:, :2] += ph
            d = np.abs(th_as_psi - tr_ps.states)
            g_th, g_ps = identify_gluing_bool(tr_th), identify_gluing_bool(tr_ps)
            s_th, s_ps = identify_seam_bool(tr_th), identify_seam_bool(tr_ps)
            # Cylinder states store the pre-impact state: check the psi guard there.
            cyl = tr_ps.states[:, -1] > 0
            cyl_guard = np.abs(tr_ps.states[cyl, 0] + tr_ps.states[cyl, 1]) if cyl.any() else np.array([np.nan])
            # How far a few steps of rounding drift go: first quarter of the run.
            q = max(2, n_steps // 4)
            rows.append({
                "slope": lab, "phi": ph, "rtol": rtol, "atol": atol, "traj": k, "n_steps": n_steps, "tau": tau,
                "max_abs_angle_diff": float(np.max(d[:, :2])),
                "max_abs_velocity_diff": float(np.max(d[:, 2:4])),
                "max_abs_s_diff": float(np.max(d[:, 4])),
                "max_abs_state_diff_first_quarter": float(np.max(d[:q, :4])),
                "n_glue_edges_theta": int(g_th.sum()), "n_glue_edges_psi": int(g_ps.sum()),
                "glue_mask_mismatches": int(np.sum(g_th != g_ps)),
                "n_seam_edges_theta": int(s_th.sum()), "seam_mask_mismatches": int(np.sum(s_th != s_ps)),
                "n_cylinder_states": int(cyl.sum()),
                "max_abs_psi_guard_on_cylinder": float(np.max(cyl_guard)),
                "max_abs_theta_bounded_screen": float(np.max(np.abs(tr_th.states[:, :2]))),
                # chyll_v2 generate_dataset discards a trajectory with max |theta| > 1.5 (ic_max_theta).
                "fails_chyll_screen": bool(np.max(np.abs(tr_th.states[:, :2])) > 1.5),
                # Cylinder states off the guard surface: spurious events of the sentinel guard function
                # (it jumps from +1 to psi_ns + psi_s < 0 when psi_ns - psi_s crosses 0.01 upward).
                "n_off_guard_cylinder_states_psi": int(np.sum(cyl_guard > 1e-9)) if cyl.any() else 0,
                "n_off_guard_cylinder_states_theta": int(np.sum(np.abs(tr_th.states[tr_th.states[:, -1] > 0, 0] + tr_th.states[tr_th.states[:, -1] > 0, 1] + 2 * ph) > 1e-9)),
                "first_off_guard_step_psi": int(np.where(cyl & (np.abs(tr_ps.states[:, 0] + tr_ps.states[:, 1]) > 1e-9))[0][0]) if (cyl & (np.abs(tr_ps.states[:, 0] + tr_ps.states[:, 1]) > 1e-9)).any() else -1,
                "seconds": el,
            })
            print(f"[semiflow] rtol {rtol:g} {lab} traj {k}: state diff {rows[-1]['max_abs_angle_diff']:.2e}/"
                  f"{rows[-1]['max_abs_velocity_diff']:.2e}, s diff {rows[-1]['max_abs_s_diff']:.2e}, "
                  f"glue mismatches {rows[-1]['glue_mask_mismatches']}, {el:.1f}s", flush=True)
    write_csv(out_dir / "semiflow_conjugacy.csv", rows)
    return rows


# ----------------------------------------------------------------------------
# Part 5: stored archives and slope records
# ----------------------------------------------------------------------------


def jump_pair_rows(source: str, phi_f: float, jm: np.ndarray, jp: np.ndarray) -> list[dict]:
    pm = jm + phi_f * SHIFT
    pp = jp + phi_f * SHIFT
    own = np.array([pd_compass._reset_map(x, phi_f) for x in jm])
    base = {
        "source": source, "phi_archive": phi_f, "n_impacts": int(jm.shape[0]),
        "max_abs_psi_guard_pre": float(np.max(np.abs(pm[:, 0] + pm[:, 1]))),
        "max_abs_theta_guard_pre": float(np.max(np.abs(jm[:, 0] + jm[:, 1] + 2 * phi_f))),
        "min_side_pre": float(np.min(pm[:, 0] - pm[:, 1])),
        "max_abs_psi_guard_post": float(np.max(np.abs(pp[:, 0] + pp[:, 1]))),
        "max_side_post": float(np.max(pp[:, 0] - pp[:, 1])),
        "max_abs_jump_plus_minus_own_reset": float(np.max(np.abs(jp - own))),
    }
    rows = []
    for lab, ph in SLOPES.items():
        other = np.array([pd_reset_psi(y, ph) for y in pm])
        r = dict(base)
        r["reset_slope"] = lab
        r["max_abs_jump_plus_psi_minus_reset_psi_other_slope"] = float(np.max(np.abs(pp - other)))
        rows.append(r)
    return rows


def archive_checks(out_dir: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    for sub in ("data", "data_fine"):
        for f in sorted((CODE_ROOT / "period_doubling" / sub / "compass_gait").glob("compass_*.npz")):
            d = np.load(f, allow_pickle=False)
            meta = json.loads(str(d["meta_json"]))
            rows += jump_pair_rows(f"period_doubling/{sub}/compass_gait/{f.name}", float(meta["phi"]),
                                   d["jump_minus"], d["jump_plus"])
    # E4 exact orbits: x_minus are pre-impact guard states, x_plus post-impact.
    e4 = np.load(E4_ORBITS / "orbits.npz")
    e4j = json.load(open(E4_ORBITS / "orbits.json"))
    for key in sorted(k for k in e4.files if k.endswith("_x_minus")):
        stem = key[: -len("_x_minus")]
        regime = stem.split("_")[0]
        phi_f = float(e4j["regimes"][regime]["phi"])
        xm = e4[key]
        # The reset of the last arc closes the orbit onto the first x_plus.
        xp = np.roll(e4[stem + "_x_plus"], -1, axis=0)
        rows += jump_pair_rows(f"E4 orbits.npz {stem}", phi_f, xm, xp)
    write_csv(out_dir / "archive_checks.csv", rows)

    # chyll_v2 slope-config records and the canonical limit-cycle IC.
    fp_rows = []
    e4 = np.load(E4_ORBITS / "orbits.npz")
    daughters = {"phi_1": "period2", "phi_2": "period4", "phi_3": "period8"}
    for key, cfg in GOSWAMI_COMPASS_SLOPE_CONFIGS.items():
        pts = []
        dkey = daughters.get(key)
        dau = e4[f"{dkey}_daughter_x_plus"] if dkey else None
        if cfg.fixed_points:
            pts = [("fixed_point", i, np.array(p)) for i, p in enumerate(cfg.fixed_points)]
        elif cfg.sampling_box is not None:
            pts = [("box_lo", 0, np.array(cfg.sampling_box[0])), ("box_hi", 0, np.array(cfg.sampling_box[1]))]
        if cfg.sampling_cloud_path:
            cloud = np.load(CODE_ROOT / cfg.sampling_cloud_path)
            pc = cloud + cfg.phi * SHIFT
            fp_rows.append({"record": key, "kind": f"cloud (n={cloud.shape[0]})", "index": "all", "phi": cfg.phi,
                            "psi_ns": "", "psi_s": "", "dpsi_ns": "", "dpsi_s": "",
                            "abs_psi_guard": float(np.max(np.abs(pc[:, 0] + pc[:, 1]))),
                            "side": float(np.max(pc[:, 0] - pc[:, 1])), "dist_to_nearest_E4_daughter_point": "",
                            "project_to_post_impact_guard": cfg.project_to_post_impact_guard, "ic_sigma": cfg.ic_sigma})
        for kind, i, x in pts:
            y = x + cfg.phi * SHIFT
            fp_rows.append({"record": key, "kind": kind, "index": i, "phi": cfg.phi,
                            "psi_ns": y[0], "psi_s": y[1], "dpsi_ns": y[2], "dpsi_s": y[3],
                            "abs_psi_guard": abs(y[0] + y[1]), "side": y[0] - y[1],
                            "dist_to_nearest_E4_daughter_point": (float(np.min(np.linalg.norm(dau - x, axis=1))) if dau is not None and kind == "fixed_point" else ""),
                            "project_to_post_impact_guard": cfg.project_to_post_impact_guard, "ic_sigma": cfg.ic_sigma})
    for lab, ph in SLOPES.items():
        y = _limit_cycle_ic(ph) + ph * SHIFT
        fp_rows.append({"record": "_limit_cycle_ic", "kind": "limit_cycle_ic", "index": lab, "phi": ph,
                        "psi_ns": y[0], "psi_s": y[1], "dpsi_ns": y[2], "dpsi_s": y[3],
                        "abs_psi_guard": abs(y[0] + y[1]), "side": y[0] - y[1], "dist_to_nearest_E4_daughter_point": "",
                        "project_to_post_impact_guard": "n/a", "ic_sigma": 0.03})
    write_csv(out_dir / "fixed_points_psi.csv", fp_rows)
    return rows, fp_rows


# ----------------------------------------------------------------------------
# Part 6: period-1 orbits in psi, Newton at phi = 0.07 rad
# ----------------------------------------------------------------------------


def period1_part(out_dir: Path) -> dict:
    from period_family_common_tube import compass_model as cm

    e4j = json.load(open(E4_ORBITS / "orbits.json"))
    rows = []
    ref = None
    for regime, rec in e4j["regimes"].items():
        o = rec["period1_orbit"]
        ph = float(o["phi"])
        xp = np.array(o["x_plus"][0])
        y = xp + ph * SHIFT
        if regime == "period1":
            ref = y
        rows.append({"source": f"E4 {regime}", "phi": ph, "phi_deg": math.degrees(ph),
                     "psi_ns_plus": y[0], "psi_s_plus": y[1], "dpsi_ns_plus": y[2], "dpsi_s_plus": y[3],
                     "period": o["period"],
                     "max_abs_multiplier": max(abs(complex(*mu)) for mu in o["multipliers"])})
    # Newton at the canonical training slope 0.07 rad, started from the 4.00 deg orbit.
    y0 = np.array(e4j["regimes"]["period1"]["period1_orbit"]["y_star"])
    t0 = time.time()
    ys, res, its, hist = cm.newton_periodic(y0, 0.07, 1)
    J = cm.jacobian_fd(ys, 0.07, 1)
    mult = np.linalg.eigvals(J)
    _, period = cm.poincare_iterate(ys, 0.07, 1)
    xp = cm.section_to_state(ys, 0.07)
    y = xp + 0.07 * SHIFT
    rows.append({"source": "Newton (this script)", "phi": 0.07, "phi_deg": math.degrees(0.07),
                 "psi_ns_plus": y[0], "psi_s_plus": y[1], "dpsi_ns_plus": y[2], "dpsi_s_plus": y[3],
                 "period": period, "max_abs_multiplier": float(np.max(np.abs(mult)))})
    for r in rows:
        yy = np.array([r["psi_ns_plus"], r["psi_s_plus"], r["dpsi_ns_plus"], r["dpsi_s_plus"]])
        r["dist_psi_to_4p00deg_orbit_point"] = float(np.linalg.norm(yy - ref))
        r["dist_theta_to_4p00deg_orbit_point"] = float(np.linalg.norm(
            (yy - r["phi"] * SHIFT) - (ref - math.radians(4.0) * SHIFT)))
    write_csv(out_dir / "period1_orbits_psi.csv", rows)
    info = {"phi": 0.07, "y_star_theta_section": ys, "x_plus_theta": xp, "x_plus_psi": y,
            "newton_residual": res, "iterations": its, "history": hist, "period": period,
            "multipliers": [complex(m_) for m_ in mult], "seconds": time.time() - t0,
            "tolerances": {"rtol": cm.RTOL, "atol": cm.ATOL, "max_step": cm.MAX_STEP, "method": cm.METHOD}}
    with open(out_dir / "period1_0p07rad.json", "w") as fh:
        json.dump(info, fh, indent=1, default=jdefault)
    return info


# ----------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-random", type=int, default=2000, help="random states per family (generic, guard)")
    ap.add_argument("--n-steps", type=int, default=600, help="tau-steps per semiflow trajectory (chyll default 600)")
    ap.add_argument("--n-traj", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--skip-semiflow", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    info = {"argv": sys.argv, "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "slopes": SLOPES, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    print("[psi] part 1: symbolic", flush=True)
    sym = symbolic_part(out)
    print(json.dumps({k: v for k, v in sym.items() if isinstance(v, bool)}, indent=1), flush=True)

    rng = np.random.default_rng(args.seed)
    states = random_states(rng, args.n_random)
    sys_by_phi = {ph: CompassGait(phi=ph) for ph in SLOPES.values()}
    print("[psi] part 2: code against formulas", flush=True)
    cvf = code_vs_formula(out, states, sys_by_phi)
    print(json.dumps(cvf, indent=1), flush=True)
    print("[psi] part 3: random states across slopes", flush=True)
    rs = random_state_checks(out, states, sys_by_phi)

    print("[psi] part 5: archives", flush=True)
    ar, fp = archive_checks(out)
    print("[psi] part 6: period-1 orbits", flush=True)
    p1 = period1_part(out)

    sf = []
    if not args.skip_semiflow:
        print("[psi] part 4: semiflow conjugacy", flush=True)
        sf = semiflow_conjugacy(out, args.n_steps, args.n_traj, args.tau, args.seed)

    def mx(rows, key, filt=lambda r: True):
        vals = [float(r[key]) for r in rows if filt(r) and r[key] != ""]
        return max(vals) if vals else None

    summary = {
        "symbolic_all_true": all(v for k, v in sym.items() if isinstance(v, bool) and k != "G_dphi_nonzero"),
        "symbolic_G_depends_on_phi": sym["G_dphi_nonzero"],
        "code_vs_formula_max": {k: max(v[k] for v in cvf.values()) for k in next(iter(cvf.values()))},
        "random": {
            "reset_max_abs_diff_across_slopes": mx(rs, "reset_max_abs_diff", lambda r: r["slope_b"] != "psi_formula"),
            "reset_max_abs_diff_vs_theta_formula_on_psi": mx(rs, "reset_max_abs_diff", lambda r: r["slope_b"] == "psi_formula"),
            "guard_max_abs_diff_vs_psi_ns_plus_psi_s": mx(rs, "guard_max_abs_diff", lambda r: r["slope_b"] == "psi_formula"),
            "side_condition_mismatches_total": sum(int(r["side_condition_mismatches"]) for r in rs),
            "field_velocity_rows_max_abs_diff": mx(rs, "field_rows01_max_abs_diff"),
            "M_max_abs_diff": mx(rs, "M_max_abs_diff"), "N_max_abs_diff": mx(rs, "N_max_abs_diff"),
            "field_minus_gravity_prediction_max_abs": mx(rs, "field_minus_gravity_prediction_max_abs"),
            "field_difference_max_abs": mx(rs, "field_difference_max_abs"),
        },
        "archives": {
            "max_abs_psi_guard_pre": mx(ar, "max_abs_psi_guard_pre"),
            "max_abs_psi_guard_post": mx(ar, "max_abs_psi_guard_post"),
            "min_side_pre": min(float(r["min_side_pre"]) for r in ar),
            "max_side_post": mx(ar, "max_side_post"),
            "max_abs_jump_plus_minus_own_reset": mx(ar, "max_abs_jump_plus_minus_own_reset"),
            "max_abs_jump_plus_minus_other_slope_reset": mx(ar, "max_abs_jump_plus_psi_minus_reset_psi_other_slope"),
        },
        "slope_records": {
            "max_abs_psi_guard_fixed_points_and_cloud": max(float(r["abs_psi_guard"]) for r in fp if not str(r["kind"]).startswith("box")),
            "max_abs_psi_guard_box_corners_before_projection": max([float(r["abs_psi_guard"]) for r in fp if str(r["kind"]).startswith("box")] or [0.0]),
            "max_dist_fixed_point_to_E4_daughter": max(float(r["dist_to_nearest_E4_daughter_point"]) for r in fp if r["dist_to_nearest_E4_daughter_point"] != ""),
        },
        "period1_0p07rad": {"newton_residual": p1["newton_residual"], "period": p1["period"],
                            "max_abs_multiplier": float(np.max(np.abs(p1["multipliers"])))},
        "semiflow_clean_rows_only": {
            "n_rows": sum(1 for r in sf if r["n_off_guard_cylinder_states_psi"] == 0),
            "max_abs_state_diff_by_rtol": {str(rt): max(max(float(r["max_abs_angle_diff"]), float(r["max_abs_velocity_diff"])) for r in sf if r["rtol"] == rt and r["n_off_guard_cylinder_states_psi"] == 0) for rt in sorted({r["rtol"] for r in sf})},
            "max_abs_s_diff_by_rtol": {str(rt): max(float(r["max_abs_s_diff"]) for r in sf if r["rtol"] == rt and r["n_off_guard_cylinder_states_psi"] == 0) for rt in sorted({r["rtol"] for r in sf})},
            "max_abs_psi_guard_on_cylinder": max(float(r["max_abs_psi_guard_on_cylinder"]) for r in sf if r["n_off_guard_cylinder_states_psi"] == 0),
        } if sf else "skipped",
        "semiflow_rows_with_spurious_events": [{k: r[k] for k in ("slope", "rtol", "traj", "n_off_guard_cylinder_states_psi", "n_off_guard_cylinder_states_theta", "first_off_guard_step_psi", "fails_chyll_screen", "max_abs_state_diff_first_quarter")} for r in sf if r["n_off_guard_cylinder_states_psi"] > 0],
        "semiflow": {
            "max_abs_state_diff_by_rtol": {str(rt): max(max(float(r["max_abs_angle_diff"]), float(r["max_abs_velocity_diff"])) for r in sf if r["rtol"] == rt) for rt in sorted({r["rtol"] for r in sf})},
            "max_abs_s_diff_by_rtol": {str(rt): max(float(r["max_abs_s_diff"]) for r in sf if r["rtol"] == rt) for rt in sorted({r["rtol"] for r in sf})},
            "max_abs_angle_diff": mx(sf, "max_abs_angle_diff"),
            "max_abs_velocity_diff": mx(sf, "max_abs_velocity_diff"),
            "max_abs_s_diff": mx(sf, "max_abs_s_diff"),
            "glue_mask_mismatches": sum(int(r["glue_mask_mismatches"]) for r in sf),
            "seam_mask_mismatches": sum(int(r["seam_mask_mismatches"]) for r in sf),
            "max_abs_psi_guard_on_cylinder": mx(sf, "max_abs_psi_guard_on_cylinder"),
        } if sf else "skipped",
        "seconds": time.time() - t_start,
    }
    info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=jdefault)
    with open(out / "run_info.json", "w") as fh:
        json.dump(info, fh, indent=1, default=jdefault)
    print(json.dumps(summary, indent=1, default=jdefault), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
