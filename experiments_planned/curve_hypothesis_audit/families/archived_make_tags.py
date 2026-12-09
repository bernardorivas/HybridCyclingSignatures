"""Ground-truth per-sample tags for the secondary runs of the archived family (curve hypothesis audit).

Writes tags CSV files in the format of edge_classes.py (sample_index,piece_kind,piece_id; 1-based, before
the stride) plus a JSON validation report next to each, into --out-dir. Nothing is written elsewhere.

    python archived_make_tags.py bb --out-dir DIR
        Bouncing-ball lifts of chyll_v2/cycling_signature/export/prepare_bouncing_ball_lift.py. Reruns the
        exporter's deterministic simulation with the arguments recorded in
        chyll_v2/cycling_signature/handoffs/2026-05-19_successful_examples_chyll_v2_repro/export_all_lifts.py
        (5 impacts for continuous_lift_chyll_v2_bb_phaseB, 15 for ..._phaseB_long; alpha 0.8; defaults
        h0 = 1, v0 = 0, n_s = 50, max_time = 10, max_step = 0.01), builds the arc and bridge tags as
        encode_lift does, re-encodes with the model and reports the largest deviation from the stored .npy
        and from the stored positions CSV of both tangent variants. This is edge_classes.py chyll-tags for
        the bouncing ball, which that tool does not cover.

    python archived_make_tags.py pd --out-dir DIR
        Period-doubling lifts (period_doubling/data*/): raw compass state data (arcs split at the stored
        impact_times with the exporter's rule: a sample at t == impact time belongs to the ending arc),
        latent and untrained-latent lifts (piece_kind 0 arc, 1 bridge; pieces are the maximal runs of equal
        piece_kind, checked against the stored impact count and n_s), and the Roessler system (one arc, no
        resets). Validates the sample count and the positions CSV against the npz.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[3]


def write_tags(path: Path, kinds, ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_index", "piece_kind", "piece_id"])
        for k, (kind, pid) in enumerate(zip(kinds, ids), start=1):
            w.writerow([k, kind, int(pid)])


def cmd_bb(args) -> int:
    sys.path.insert(0, str(CODE_ROOT))
    import torch
    torch.set_num_threads(1)
    from chyll_v2.cycling_signature.export import prepare_rimless_lift as pr
    from chyll_v2.chyll_v2.systems.bouncing_ball import BouncingBall
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks

    run = CODE_ROOT / "chyll_v2" / "runs" / "bouncing_ball_phaseB_finetune"
    data = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / "bouncing_ball"
    cfg = pr.load_config(run / "config.json")
    cfg.device = "cpu"
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(pr.load_state_dict(run / "model.pt"))
    nets.eval()
    out = Path(args.out_dir)
    ok = True
    for base, n_impacts in (("continuous_lift_chyll_v2_bb_phaseB", 5), ("continuous_lift_chyll_v2_bb_phaseB_long", 15)):
        system = BouncingBall(alpha=0.8)
        segments, jump_pairs = pr.simulate_limit_cycle(
            system=system, x0=np.array([1.0, 0.0], dtype=np.float64), n_impacts=n_impacts, max_time=10.0,
            max_step=0.01, rtol=cfg.sim_rtol, atol=cfg.sim_atol)
        n_s = 50
        kinds, ids = [], []
        for j, seg in enumerate(segments):
            kinds += ["arc"] * len(seg)
            ids += [j] * len(seg)
            if j < len(jump_pairs):
                kinds += ["cylinder"] * n_s
                ids += [j] * n_s
        rep = {"base": base, "n_impacts_arg": n_impacts, "n_arcs": len(segments), "n_jumps": len(jump_pairs),
               "arc_lengths": [int(len(s)) for s in segments], "n_s": n_s, "n_samples_tags": len(kinds)}
        z, _, tags = pr.encode_lift(nets.encoder, segments, jump_pairs, n_s)
        rep["tags_equal_encode_lift_tags"] = bool([("arc" if t[0] == "arc" else "cylinder", t[1]) for t in tags] == list(zip(kinds, ids)))
        for variant in ("", "_vfield"):
            npy = data / f"{base}{variant}.npy"
            pos = data / f"{base}{variant}_positions.csv"
            zs = np.load(npy)
            P = np.loadtxt(pos)
            key = variant or "_diff"
            rep[f"n_samples_stored{key}"] = int(zs.shape[0])
            rep[f"length_match{key}"] = bool(zs.shape[0] == len(kinds) and P.shape[0] == len(kinds))
            if rep[f"length_match{key}"]:
                rep[f"max_abs_dev_reencoded_vs_stored_npy{key}"] = float(np.max(np.abs(z - zs)))
                rep[f"max_abs_dev_reencoded_vs_positions_csv{key}"] = float(np.max(np.abs(z - P)))
            ok &= rep[f"length_match{key}"]
        write_tags(out / f"{base}_tags.csv", kinds, ids)
        (out / f"{base}_tags.json").write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep))
    return 0 if ok else 2


def runs_of(a):
    """Start indices and values of the maximal runs of equal values of a 1-d array."""
    a = np.asarray(a)
    starts = np.r_[0, np.nonzero(np.diff(a) != 0)[0] + 1]
    return starts, a[starts]


def cmd_pd(args) -> int:
    pd = CODE_ROOT / "period_doubling"
    out = Path(args.out_dir)
    regimes = ("period1", "period2", "period4", "period8", "chaos")
    sets = [("raw_compass", pd / "data" / "compass_gait", "compass_{r}", regimes),
            ("latent_compass", pd / "data" / "compass_gait_latent", "compass_{r}", regimes),
            ("latent_untrained_compass", pd / "data" / "compass_gait_latent_untrained", "compass_{r}", ("period1", "period2")),
            ("fine_latent_compass", pd / "data_fine" / "compass_gait_latent", "compass_{r}", regimes),
            ("roessler", pd / "data" / "roessler", "roessler_{r}", regimes)]
    ok = True
    for name, folder, pat, regs in sets:
        for r in regs:
            base = pat.format(r=r)
            z = np.load(folder / f"{base}.npz", allow_pickle=False)
            meta = json.loads(str(z["meta_json"]))
            x = z["x"]; t = z["t"]
            P = np.loadtxt(folder / f"{base}_positions.csv")
            rep = {"set": name, "base": base, "npz": str(folder / f"{base}.npz"), "n_samples_npz": int(len(x)),
                   "n_samples_positions_csv": int(P.shape[0]),
                   "max_abs_dev_positions_csv_vs_npz_x": float(np.max(np.abs(P - x))) if P.shape == x.shape else None}
            if name == "raw_compass":
                it = np.asarray(z["impact_times"])
                ids = np.searchsorted(it, t, side="left")
                kinds = ["arc"] * len(t)
                # distance of every impact time to the nearest sample time (ties decide the arc of a sample)
                near = np.min(np.abs(t[None, :] - it[:, None]), axis=1) if len(it) else np.array([])
                n_two = int(np.sum(np.bincount(np.searchsorted(t, it, side="left"), minlength=len(t) + 1) > 1))
                rep.update({"n_impacts": int(len(it)), "impacts_in_sample_range": int(np.sum((it > t[0]) & (it <= t[-1]))),
                            "min_impact_to_sample_time": float(near.min()) if len(near) else None,
                            "sample_intervals_with_two_impacts": n_two, "dt": float(np.median(np.diff(t)))})
            elif name == "roessler":
                ids = np.zeros(len(t), dtype=np.int64)
                kinds = ["arc"] * len(t)
                rep.update({"note": "continuous system, no resets: one arc"})
            else:
                pk = np.asarray(z["piece_kind"]).astype(int)
                st, vals = runs_of(pk)
                ids = np.zeros(len(pk), dtype=np.int64)
                n_arc = n_br = 0
                bounds = np.r_[st, len(pk)]
                br_len = []
                for a, b, v in zip(bounds[:-1], bounds[1:], vals):
                    if v == 0:
                        ids[a:b] = n_arc; n_arc += 1
                    else:
                        ids[a:b] = n_br; n_br += 1; br_len.append(int(b - a))
                kinds = ["arc" if v == 0 else "cylinder" for v in pk]
                n_imp = int(meta.get("n_impacts_bridged", -1)); n_s = int(meta.get("n_s", -1))
                rep.update({"n_arc_runs": n_arc, "n_bridge_runs": n_br, "n_impacts_bridged_meta": n_imp, "n_s_meta": n_s,
                            "bridge_run_lengths_unique": sorted(set(br_len)),
                            "bridge_runs_match_meta": bool(n_br == n_imp and set(br_len) == {n_s}),
                            "first_kind": int(pk[0]), "last_kind": int(pk[-1])})
                ok &= rep["bridge_runs_match_meta"]
            ok &= rep["n_samples_npz"] == rep["n_samples_positions_csv"]
            write_tags(out / f"pd_{name}_{r}_tags.csv", kinds, ids)
            (out / f"pd_{name}_{r}_tags.json").write_text(json.dumps(rep, indent=2))
            print(json.dumps(rep))
    return 0 if ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("bb", cmd_bb), ("pd", cmd_pd)):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", required=True)
        p.set_defaults(func=fn)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
