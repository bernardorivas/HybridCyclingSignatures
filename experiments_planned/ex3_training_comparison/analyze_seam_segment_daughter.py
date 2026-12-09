"""Ex3 analysis with the seam segment on the daughter lifts only (decision 31 of 2026-11-19, recheck variant).

Same arguments and outputs as ``analyze_seam_segment.py``. The period-1 lifts, and therefore the comparison tubes
(core, phase, w, R, t_max) and the predictor-corrector shared-tube rule, are built with the original construction of
``ex3_topology.assemble``, exactly as in the reviewed batch. Only the daughter lifts use the M6 seam segment. This keeps
the comparison space of every row fixed and identical to the reviewed batch, so that a change in a row comes from the
daughter polyline alone. It is used to recheck the category (a) statements of the batch (index and F_p ranks at the old
bound, F_2 onsets above it). ``analyze_seam_segment.py`` applies the segment to both lifts.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_checked  # noqa: E402,F401
import analyze  # noqa: E402
import ex3_topology as topo  # noqa: E402
import seam_segment  # noqa: E402

seam_segment.install(analyze)
_ORIG_BUILD_LIFT = topo.build_lift


def build_lift_daughter_only(encoder, orb, C, delta=None, pieces=None, samples_per_stride=topo.SAMPLES_PER_STRIDE):
    if orb.kind == "period1":
        topo.assemble = seam_segment._ORIG_ASSEMBLE
        try:
            return _ORIG_BUILD_LIFT(encoder, orb, C, delta=delta, pieces=pieces, samples_per_stride=samples_per_stride)
        finally:
            topo.assemble = seam_segment.assemble_seam_segment
    return _ORIG_BUILD_LIFT(encoder, orb, C, delta=delta, pieces=pieces, samples_per_stride=samples_per_stride)


topo.build_lift = build_lift_daughter_only

if __name__ == "__main__":
    raise SystemExit(analyze.main())
