"""Test fixtures for E5_watch.py: mock E5 and E5b roots in the scratchpad whose lifts are symlinks
to archived lifts. Nothing is written outside the scratchpad."""
import json, os, sys
from pathlib import Path
S = Path(sys.argv[1]); S.mkdir(parents=True, exist_ok=True)
CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
JUL = ["/home/bernardo/.juliaup/bin/julia", f"--project={CODE}/period_doubling/julia", str(CODE / "chyll_v2/cycling_signature/julia/run_subsegments.jl")]
PY = str(CODE / ".venv/bin/python")
def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists(): os.symlink(src, dst)
root = S / "mock_e5"
plan = []
# rimless
rd = CODE / "chyll_v2/cycling_signature/data/rimless_wheel"
lift = root / "rimless/seed_001/lift"
link(lift / "rimless_seed_001_positions.csv", rd / "continuous_lift_chyll_v2_phaseB_positions.csv")
link(lift / "rimless_seed_001_tangents.csv", rd / "continuous_lift_chyll_v2_phaseB_tangents.csv")
link(lift / "rimless_seed_001.npy", rd / "continuous_lift_chyll_v2_phaseB.npy")
for suf in ("birth_summary.csv", "metadata.txt", "rank_at_radius.csv", "rank_heatmap_rank0.csv", "rank_heatmap_rank1.csv", "segment_starts.csv"):
    link(lift / f"subsegments_rimless_seed_001_{suf}", rd / f"subsegments_chyll_v2_phaseB_diff_{suf}")
m = CODE / "chyll_v2/runs/rimless_wheel_phaseB_finetune"
plan.append({"experiment": "rimless", "seed": 1, "stage": "export", "argv": [PY, "x", "--model", str(m / "model.pt"), "--config", str(m / "config.json"), "--out-dir", str(lift), "--base", "rimless_seed_001", "--tangent-mode", "tagaware"]})
plan.append({"experiment": "rimless", "seed": 1, "stage": "signature", "argv": JUL + ["--data-dir", str(lift), "--base", "rimless_seed_001", "--boxsize", "0.3", "--sb-radius", "1", "--segment-lengths", "20:10:300", "--n-runs", "100", "--seed", "20260512", "--r-max", "0.002", "--eval-radius", "0.001", "--max-rank", "3", "--progress", "true"]})
# phi007
cd = CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007"
lift = root / "phi007/seed_001/lift"
link(lift / "compass_phi007_seed_001_positions.csv", cd / "continuous_lift_chyll_v2_compass_positions.csv")
link(lift / "compass_phi007_seed_001_tangents.csv", cd / "continuous_lift_chyll_v2_compass_tangents.csv")
link(lift / "compass_phi007_seed_001.npy", cd / "continuous_lift_chyll_v2_compass.npy")
for suf in ("birth_summary.csv", "metadata.txt", "rank_at_radius.csv", "rank_heatmap_rank0.csv", "rank_heatmap_rank1.csv", "segment_starts.csv"):
    link(lift / f"subsegments_compass_phi007_seed_001_{suf}", cd / f"subsegments_chyll_v2_compass_phaseA_{suf}")
m = CODE / "chyll_v2/runs/compass_gait_phi007"
plan.append({"experiment": "phi007", "seed": 1, "stage": "export", "argv": [PY, "x", "--model", str(m / "model.pt"), "--config", str(m / "config.json"), "--out-dir", str(lift), "--base", "compass_phi007_seed_001", "--tangent-mode", "tagaware"]})
plan.append({"experiment": "phi007", "seed": 1, "stage": "signature", "argv": JUL + ["--data-dir", str(lift), "--base", "compass_phi007_seed_001", "--boxsize", "0.3", "--sb-radius", "1", "--segment-lengths", "20:10:600", "--n-runs", "200", "--seed", "20260512", "--r-max", "0.5", "--eval-radius", "0.05", "--max-rank", "3", "--progress", "true"]})
# phi_3 cascade (archived period-8 latent lift, eval radius 0.1 of the archived run)
ld = CODE / "period_doubling/data/compass_gait_latent"
lift = root / "phi_3/seed_001/lift"
for f in ("compass_period8_positions.csv", "compass_period8_tangents.csv", "compass_period8_tangents_fdta.csv", "compass_period8.npz", "report_compass_period8.txt"):
    link(lift / f, ld / f)
for suf in ("birth_summary.csv", "rank_heatmap_rank0.csv", "rank_heatmap_rank1.csv", "segment_starts.csv"):
    link(lift / f"subsegments_compass_period8_{suf}", ld / "signatures" / f"subsegments_compass_period8_{suf}")
link(lift / "subsegments_compass_period8_rank_at_radius.csv", ld / "signatures" / "subsegments_compass_period8_rank_at_radius_r0p1.csv")
meta = (ld / "signatures/subsegments_compass_period8_metadata.txt").read_text() + "eval_radius=0.1\n"
(lift / "subsegments_compass_period8_metadata.txt").write_text(meta)
runs = root / "phi_3/seed_001/runs"
link(runs / "compass_gait_phi_3_5.02deg", CODE / "chyll_v2/runs/compass_gait_phi_3_5.02deg")
plan.append({"experiment": "phi_3", "seed": 1, "stage": "export_matched_fixed_data", "argv": [PY, "x", "--runs-dir", str(runs), "--regimes", "period8", "--out-dir", str(lift)]})
plan.append({"experiment": "phi_3", "seed": 1, "stage": "signature", "argv": JUL + ["--data-dir", str(lift), "--base", "compass_period8", "--boxsize", "0.45", "--sb-radius", "1", "--segment-lengths", "20:20:800", "--n-runs", "150", "--seed", "20260512", "--r-max", "0.45", "--eval-radius", "0.1", "--max-rank", "3", "--progress", "true"]})
(root / "_stages").mkdir(exist_ok=True)
for e in ("rimless", "phi007", "phi_3"):
    (root / "_stages" / f"{e}_seed_001_signature.done").write_text("elapsed_seconds=1\n")
(root / "matched-plan.json").write_text(json.dumps({"plan": plan}, indent=2))
(root / "matched-outcomes.json").write_text("{}\n")
# E5b plan from the E5b driver's own build_plan (plan only, output root in the scratchpad)
sys.path.insert(0, str(CODE / "experiments_planned"))
import run_multiseed_encoder_only as eo
rootb = S / "mock_e5b"
planb = eo.build_plan([1, 2], rootb, "cuda", "phi_3", ["spec", "e5_weights"], 20260512, "julia", [], [])
rootb.mkdir(exist_ok=True)
(rootb / "encoder-only-plan.json").write_text(json.dumps({"plan": planb}, indent=2, default=str))
roots = [{"name": "matched_gpu", "family": "E5", "root": str(root), "plan": "matched-plan.json", "outcomes": "matched-outcomes.json", "session": None},
         {"name": "encoder_only", "family": "E5b", "root": str(rootb), "plan": "encoder-only-plan.json", "outcomes": "encoder-only-outcomes.json", "session": None}]
(S / "roots.json").write_text(json.dumps(roots, indent=2))
print("wrote", S)
