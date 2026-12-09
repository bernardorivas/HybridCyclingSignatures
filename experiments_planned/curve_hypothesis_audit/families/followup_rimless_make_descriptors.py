"""Writes the audit descriptors for the rimless above-bound package runs (follow-up 2026-11-18).

Run once; the descriptors go to followup_descriptors/. The ground truth is the tags file of the archived audit of the same lift (the lift copies in the run folders are byte-identical to the archived lift CSVs, checked with cmp)."""
import json
from pathlib import Path

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
RUN = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/rimless_above_bound"
TAGS = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/archived/archived_rimless_phaseB_diff/tags.csv"
OUT = Path(__file__).resolve().parent / "followup_descriptors"

for tag, base in (("diff", "continuous_lift_chyll_v2_phaseB"), ("vfield", "continuous_lift_chyll_v2_phaseB_vfield")):
    d = {
        "label": f"followup_rimless_phaseB_{tag}_above_bound",
        "positions": str(RUN / base / f"{base}_positions.csv"),
        "tangents": str(RUN / base / f"{base}_tangents.csv"),
        "boxsize": 0.3, "sb_radius": 1, "stride": 1, "r_max": 0.3,
        "report_radii": [0.001, 0.002, 0.255, 0.275, 0.3],
        "stored_dir": str(RUN / base),
        "stored_prefix": f"subsegments_{base}",
        "field": 2,
        "max_rank": 3,
        "ground_truth": {"type": "tags_csv", "path": str(TAGS)},
        "package_check": 40, "tri_samples": 1000,
        "tri_radii": [0.001, 0.002, 0.01, 0.05, 0.1, 0.2, 0.3],
    }
    (OUT / f"followup_rimless_phaseB_{tag}_above_bound.json").write_text(json.dumps(d, indent=1) + "\n")
