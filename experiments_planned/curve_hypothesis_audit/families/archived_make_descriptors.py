"""Run descriptors (run_audit.py format) for the secondary runs of the archived family.

Reads every stored *_metadata.txt of the bouncing-ball runs and of the period-doubling runs, maps the
recorded lift paths (written on the Mac or on Windows) to this clone, checks that the sample count, the
stride and the stored files agree, and writes one descriptor per run into --out-dir, with the ground truth
written by archived_make_tags.py (tags_csv, before the stride).

    python archived_make_descriptors.py --tags-dir <.../archived/_ground_truth> --out-dir <families/archived_secondary_descriptors>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[3]


def read_meta(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def count_rows(path: Path) -> int:
    with open(path) as fh:
        return sum(1 for ln in fh if ln.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    tags_dir = Path(a.tags_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    # bouncing ball
    bb = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / "bouncing_ball"
    for prefix in ("long_finerad", "long_plateau", "long_plateau_vfield", "widerad", "widerad_vfield"):
        sp = f"subsegments_chyll_v2_bb_phaseB_{prefix}"
        runs.append(dict(label=f"archived_bb_phaseB_{prefix}", stored_dir=bb, stored_prefix=sp, lift_dir=bb,
                         tags=tags_dir / (("continuous_lift_chyll_v2_bb_phaseB_long" if prefix.startswith("long") else "continuous_lift_chyll_v2_bb_phaseB") + "_tags.csv"),
                         radii_key="eval_radius"))
    pd = CODE_ROOT / "period_doubling"
    regimes = ("period1", "period2", "period4", "period8", "chaos")
    for name, lift_dir, regs, stem in (
            ("raw_compass", pd / "data" / "compass_gait", regimes, "compass"),
            ("latent_compass", pd / "data" / "compass_gait_latent", regimes, "compass"),
            ("latent_untrained_compass", pd / "data" / "compass_gait_latent_untrained", ("period1", "period2"), "compass"),
            ("fine_latent_compass", pd / "data_fine" / "compass_gait_latent", regimes, "compass"),
            ("roessler", pd / "data" / "roessler", regimes, "roessler")):
        for r in regs:
            runs.append(dict(label=f"archived_pd_{name}_{r}", stored_dir=lift_dir / "signatures", stored_prefix=f"subsegments_{stem}_{r}",
                             lift_dir=lift_dir, tags=tags_dir / f"pd_{name}_{r}_tags.csv", radii_key="eval_radii"))
    index = []
    for R in runs:
        meta_path = R["stored_dir"] / f"{R['stored_prefix']}_metadata.txt"
        m = read_meta(meta_path)
        # map the recorded lift paths to this clone: same file name in the lift folder of the run
        pos_name = m["positions"].replace("\\", "/").split("/")[-1]
        tan_name = m["tangents"].replace("\\", "/").split("/")[-1]
        pos = R["lift_dir"] / pos_name
        tan = R["lift_dir"] / tan_name
        assert pos.exists() and tan.exists(), (pos, tan)
        stride = int(m.get("stride", "1"))
        n = count_rows(pos)
        assert n == int(m["samples"]), (R["label"], n, m["samples"])
        assert count_rows(R["tags"]) - 1 == n, (R["label"], "tags", count_rows(R["tags"]) - 1, n)
        if "samples_post_stride" in m:
            assert len(range(0, n, stride)) == int(m["samples_post_stride"]), (R["label"], "stride")
        radii = [float(x) for x in m[R["radii_key"]].split(",")]
        for f in ("rank_heatmap_rank0.csv", "segment_starts.csv", "birth_summary.csv"):
            assert (R["stored_dir"] / f"{R['stored_prefix']}_{f}").exists(), (R["label"], f)
        D = {"label": R["label"], "positions": str(pos), "tangents": str(tan),
             "boxsize": float(m["boxsize"]), "sb_radius": int(float(m["sb_radius"])) if float(m["sb_radius"]).is_integer() else float(m["sb_radius"]),
             "stride": stride, "r_max": float(m["r_max"]), "report_radii": radii,
             "stored_dir": str(R["stored_dir"]), "stored_prefix": R["stored_prefix"], "field": 2,
             "ground_truth": {"type": "tags_csv", "path": str(R["tags"])},
             "metadata_file": str(meta_path), "metadata_beta1_Y": int(m["beta1_Y"]), "metadata_C": float(m["C"]),
             "metadata_dim": int(m["dim"]), "metadata_samples": int(m["samples"]),
             "metadata_samples_post_stride": int(m.get("samples_post_stride", m["samples"])),
             "metadata_n_runs": int(m["n_runs"]), "metadata_r_subdivisions": int(m["r_subdivisions"])}
        (out / f"{R['label']}.json").write_text(json.dumps(D, indent=1) + "\n")
        index.append(R["label"])
        print(R["label"], pos_name, tan_name, "stride", stride, "radii", radii, "beta1_Y", m["beta1_Y"])
    (out / "index.txt").write_text("\n".join(index) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
