"""Independent recomputation of the stored report statistics and of the chord between the two stored tangent files, for the review of this experiment.

The exporter's simulation (simulate_limit_cycle) is rerun, the samples are encoded and decoded in float32 with the chyll_v2 modules as the exporter does, and the reconstruction and seam-gap statistics of report_continuous_lift_*.txt are recomputed. Nothing here calls uniform_error_bounds.py.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/review_stored_report.py --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.config import CHyLLv2Config  # noqa: E402
from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export.prepare_rimless_lift import simulate_limit_cycle  # noqa: E402

SPEC = {
    "rimless": dict(run="rimless_wheel_phaseB_finetune", lift="rimless_wheel", base="continuous_lift_chyll_v2_phaseB", n_impacts=5, max_time=50.0),
    "compass": dict(run="compass_gait_phi007", lift="compass_gait_phi007", base="continuous_lift_chyll_v2_compass", n_impacts=10, max_time=5.0),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    out = {}
    for name, spec in SPEC.items():
        run_dir = CODE_ROOT / "chyll_v2" / "runs" / spec["run"]
        payload = json.loads((run_dir / "config.json").read_text())
        allowed = {f.name for f in fields(CHyLLv2Config)}
        cfg = CHyLLv2Config(**{k: v for k, v in payload.items() if k in allowed})
        module = CHyLLv2Networks(cfg)
        module.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        module.eval()
        if name == "rimless":
            system, x0 = RimlessWheel(), np.array([-0.2, 0.54])
        else:
            system, x0 = CompassGait(phi=0.07), np.array([-0.07 - 0.27, -0.07 + 0.27, -0.38, -1.09])
        segments, jumps = simulate_limit_cycle(system=system, x0=x0, n_impacts=spec["n_impacts"], max_time=spec["max_time"], max_step=0.01, rtol=cfg.sim_rtol, atol=cfg.sim_atol)
        s_values = np.linspace(0.0, 1.0, 52)[1:-1]
        pieces = []
        for j, seg in enumerate(segments):
            pieces.append(np.hstack([seg, np.zeros((len(seg), 1))]))
            if j < len(jumps):
                pieces.append(np.hstack([np.tile(jumps[j][0], (50, 1)), s_values[:, None]]))
        x = np.vstack(pieces)
        with torch.no_grad():
            z = module.encoder(torch.as_tensor(x, dtype=torch.float32))
            rec = module.decoder(z).numpy()
            top = module.encoder(torch.as_tensor(np.array([np.append(g, 1.0) for g, _ in jumps]), dtype=torch.float32))
            bot = module.encoder(torch.as_tensor(np.array([np.append(r, 0.0) for _, r in jumps]), dtype=torch.float32))
        err = np.linalg.norm(rec - x, axis=1)
        gap = (top - bot).norm(dim=1).numpy()
        lift_dir = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / spec["lift"]
        stored = np.loadtxt(lift_dir / f"{spec['base']}_positions.csv")
        diff = np.loadtxt(lift_dir / f"{spec['base']}_tangents.csv")
        vfield = np.loadtxt(lift_dir / f"{spec['base']}_vfield_tangents.csv")
        chord = np.linalg.norm(diff - vfield, axis=1)
        out[name] = dict(
            n_samples=int(len(x)),
            regenerated_positions_max_abs_difference_to_stored=float(np.abs(z.numpy() - stored).max()),
            reconstruction_mean=float(err.mean()),
            reconstruction_p95=float(np.percentile(err, 95)),
            reconstruction_max=float(err.max()),
            reconstruction_argmax=int(err.argmax()),
            seam_gap_mean=float(gap.mean()),
            seam_gap_max=float(gap.max()),
            stored_diff_vs_vfield_tangent_chord_max=float(chord.max()),
            stored_diff_vs_vfield_tangent_chord_argmax=int(chord.argmax()),
        )
    target = args.out_dir / "review"
    target.mkdir(parents=True, exist_ok=True)
    (target / "stored_report_recomputation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
