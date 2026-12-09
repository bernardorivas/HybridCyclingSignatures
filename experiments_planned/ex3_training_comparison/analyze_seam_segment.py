"""Ex3 analysis with the seam segment at the reset (decision 31 of 2026-11-19). Same arguments and outputs as
``analyze_checked.py``, which it imports unchanged (and with it ``analyze_reviewed``, ``analyze``, ``ex3_models`` and
``ex3_topology``). The only change is the construction of the closed lift at the reset of a learned encoder: the M6
segment from E(g, 1) to E(r(g), 0) with corners at both ends replaces the corner samples at E(g, 1) followed by the gap
edge (``seam_segment.py``). Every rule of the analysis (metric, C, delta, refinement target, thinning, tube rule,
thresholds, categories, phase map) is unchanged. On an exact suspension the lift is identical to the original.

The topology rows carry, in addition: ``h_junction`` (largest consecutive d_C at the resets), ``seam_gap_position_max``
and ``_min`` (|E(g, 1) - E(r(g), 0)| over the resets of the lift), ``seam_beta_max`` (largest new seam angle),
``seam_theta_old_max`` (largest old seam angle u^- to u^+), ``seam_eps_seg`` (the Hausdorff bound of the construction
to the set R_E of M6, see ``seam_segment.py``), ``F*_offset_radius_above_eps_seg`` and the distance to the core over
arc and bridge samples only. ``gap_max`` is 0 (no gap edge).

Run from ``code/``: ``.venv/bin/python experiments_planned/ex3_training_comparison/analyze_seam_segment.py --out-dir
<new folder> --data-dir <data> --runs-root <runs> --archived all --exact --parts topology --C-values 1.0``.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_checked  # noqa: E402,F401  (applies analyze_reviewed and the checked corrections)
import analyze  # noqa: E402
import seam_segment  # noqa: E402

seam_segment.install(analyze)

if __name__ == "__main__":
    raise SystemExit(analyze.main())
