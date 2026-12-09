"""Entry point of the Ex3 analysis after the second check (2026-11-18). Same arguments and outputs as ``analyze.py``.

It imports ``analyze_reviewed`` (which applies all of its replacements to ``analyze``, ``ex3_models`` and
``ex3_topology``) and adds two corrections. ``analyze.py``, ``ex3_models.py``, ``ex3_topology.py``,
``analyze_reviewed.py`` and ``phase_map_checks.py`` are not modified. No rule of the analysis changes.

1. Index stages when the rank scan did not reach the bound. ``analyze.stages_resolved`` reports the last index g at or
   below h as "index at the bound" without checking that the scan reached h. When the scan stops below h (edge budget,
   or t_max < h) the row then states a stage at t = h that was never computed, while ``index_at_bound`` correctly
   reads None. Here such a row has no stage at h. This changes nothing on a row whose scan reached h
   (``scan_reached_h`` True), which includes every row of the reviewed reference arm.
2. Rollout time grid. ``analyze.fit_metrics`` builds the evaluation times with ``torch.linspace`` in float32 and casts
   them to float64, so the times carry float32 rounding (up to about 2.4e-7 at t = 5, relative 6e-8, the same size as
   the rollout tolerance rtol 1e-7 that made the review cast the field to float64). Here the times are k * tau in
   float64, with tau the configured time step of every model of the experiment; the call refuses a grid that does not
   match k * tau to 1e-6.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torchdiffeq import odeint as _odeint

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_reviewed  # noqa: E402,F401  (applies the reviewed replacements)
import analyze  # noqa: E402
import ex3_models  # noqa: E402

CHECK_VERSION = "analyze_checked 2026-11-18 (analyze_reviewed + stages and time-grid fixes)"

# ----------------------------------------------------------------------
# 1. Index stages only when the scan reached h
# ----------------------------------------------------------------------

_orig_stages = analyze.stages_resolved


def _scan_reached_h(rd: dict) -> bool:
    if rd.get("stopped") == "g = 1":
        return True
    rs = rd.get("radius_scanned")
    return rs is not None and rs >= rd["h"]


def stages_resolved_checked(rd: dict) -> list:
    if not _scan_reached_h(rd):
        return []
    return _orig_stages(rd)


analyze.stages_resolved = stages_resolved_checked

_reviewed_rows = analyze.topology_rows


def topology_rows_checked(topo_res, exact_ref):
    rows = _reviewed_rows(topo_res, exact_ref)
    for row in rows:
        if "error" in row:
            continue
        if row.get("scan_reached_h") is False:
            row["stages_resolved_note"] = "scan did not reach h: no stage at or above the bound is stated"
        row["analysis_version"] = CHECK_VERSION
    return rows


analyze.topology_rows = topology_rows_checked

# ----------------------------------------------------------------------
# 2. Rollout times in float64
# ----------------------------------------------------------------------

_TAU = float(ex3_models.compass_config().tau)


def _odeint_times64(func, y0, t, **kw):
    n = len(t)
    t64 = torch.arange(n, dtype=torch.float64) * _TAU
    if float((t.to(torch.float64) - t64).abs().max()) > 1e-6:
        raise ValueError("rollout grid is not k * tau; refusing to replace it")
    return _odeint(func, y0, t64.to(dtype=y0.dtype), **kw)


analyze.odeint = _odeint_times64

if __name__ == "__main__":
    raise SystemExit(analyze.main())
