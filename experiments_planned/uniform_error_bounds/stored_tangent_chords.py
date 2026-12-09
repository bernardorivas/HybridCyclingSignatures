"""Chord between the stored finite-difference tangents and the stored vector-field tangents of the two canonical lifts.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/stored_tangent_chords.py --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
LIFTS = {
    "rimless": ("rimless_wheel", "continuous_lift_chyll_v2_phaseB"),
    "compass": ("compass_gait_phi007", "continuous_lift_chyll_v2_compass"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    out = {}
    for name, (folder, base) in LIFTS.items():
        data = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / folder
        diff = np.loadtxt(data / f"{base}_tangents.csv")
        vfield = np.loadtxt(data / f"{base}_vfield_tangents.csv")
        chord = np.linalg.norm(diff - vfield, axis=1)
        out[name] = dict(n_samples=int(len(chord)), max_chord=float(chord.max()), argmax_sample=int(chord.argmax()), mean_chord=float(chord.mean()), median_chord=float(np.median(chord)))
    path = args.out_dir / "stored_tangent_chords.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
