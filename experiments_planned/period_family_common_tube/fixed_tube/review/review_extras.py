#!/usr/bin/env python3
"""Review extras for the fixed-tube E4 rerun.

1. Slope-relative coordinates on E4's stored daughter lifts (theta coordinates, translated here): psi_ns + psi_s at every guard and reset state, the side condition, and the reset S_phi o R o S_phi^{-1} for the five slopes (``period_doubling/compass.py`` ``_reset_map``), compared bitwise across slopes and with the stored reset states.
2. Derived numbers from ``recompute_independent.json``: the grid radii R (step 0.005) that would put the period-2 F_2 onset inside the certified range at C = 0.2 (post hoc, not a result), and the upper bound on R_hi at C = 1 implied by the cap T_1 alone.
No C = 1 daughter quantity is computed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures")
sys.path.insert(0, str(ROOT / "code/period_doubling"))
from compass import _reset_map  # noqa: E402

E4 = ROOT / "code/experiments_planned/outputs/period_family_common_tube_2026-11-17"
FT = E4 / "fixed_tube_2026-11-18"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    reg = json.loads((E4 / "orbits/orbits.json").read_text())["regimes"]
    phis = [reg[r]["phi"] for r in ("period1", "period2", "period4", "period8", "chaos")]
    lifts = {"period2_4p75_spacing0p005": (E4 / "lifts_spacing0p005/compass_slope4p75_period2_orbit_corner_filled.npz", reg["period2"]["phi"]),
             "period4_5p00_spacing0p005": (E4 / "lifts_spacing0p005/compass_slope5p00_period4_orbit_corner_filled.npz", reg["period4"]["phi"]),
             "period8_5p02_spacing0p005": (E4 / "lifts_spacing0p005_period8/compass_slope5p02_period8_orbit_corner_filled.npz", reg["period8"]["phi"]),
             "period8_5p02_spacing0p01": (E4 / "lifts_spacing0p01_period8/compass_slope5p02_period8_orbit_corner_filled.npz", reg["period8"]["phi"])}
    res = {"psi_checks": {}}
    for name, (f, phi) in lifts.items():
        z = np.load(f)
        kd, s, P = z["kind"], z["s_bridge"], z["positions"]
        g = P[(kd == 1) & (np.abs(s) < 1e-12), :4].copy()
        rg = P[(kd == 1) & (np.abs(s - 1) < 1e-12), :4].copy()
        g[:, :2] += phi
        rg[:, :2] += phi
        resets = []
        for ph in phis:
            x = g.copy(); x[:, :2] -= ph
            y = np.array([_reset_map(xi, ph) for xi in x]); y[:, :2] += ph
            resets.append(y)
        res["psi_checks"][name] = {
            "n_jumps": int(len(g)),
            "max_abs_guard_psi_sum": float(np.max(np.abs(g[:, 0] + g[:, 1]))),
            "max_abs_reset_psi_sum": float(np.max(np.abs(rg[:, 0] + rg[:, 1]))),
            "min_guard_psi_ns_minus_psi_s": float(np.min(g[:, 0] - g[:, 1])),
            "max_reset_psi_ns_minus_psi_s": float(np.max(rg[:, 0] - rg[:, 1])),
            "resets_bitwise_equal_across_five_slopes": bool(all(np.array_equal(resets[0], y) for y in resets[1:])),
            "max_abs_reset_minus_nearest_stored_reset_state": float(np.max(np.min(np.abs(resets[0][:, None, :] - rg[None, :, :]).max(-1), axis=1))),
        }
    rec = json.loads((FT / "review_2026-11-18/recompute_independent.json").read_text())
    p2 = rec["daughters_C0p2"]["period2"]
    T02 = rec["caps"]["0.2"]["T_first_edge_abs_theta_ge_third"]
    T1 = rec["caps"]["1.0"]["T_first_edge_abs_theta_ge_third"]
    Rmin = p2["rho"] + p2["F2_onset_t"] / 2
    Rsup = T02 / 2
    grid = [round(0.005 * k, 3) for k in range(int(math.ceil(Rmin / 0.005)), int(math.floor(Rsup / 0.005)) + 1) if 0.005 * k >= Rmin and 2 * 0.005 * k < T02]
    res["post_hoc_C0p2_period2_F2"] = {
        "note": "post hoc, not a result: radii R for which t_adm = 2 (R - rho) reaches the F_2 onset and 2R < T_0.2",
        "R_lower": Rmin, "R_upper_exclusive": Rsup, "grid_radii": grid,
        "factor_needed_in_rule_2R_le_f_b": 2 * grid[0] / T02 if grid else None,
        "R_upper_exact_cocycle": rec["C0p2_smallest_triangle_with_nonzero_theta_sum"]["diameter"] / 2,
    }
    res["C1_cap_only"] = {"T_1": T1, "R_hi_upper_bound_from_T1": math.floor(0.9 * T1 / 2 / 0.005 + 1e-9) * 0.005}
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
