#!/usr/bin/env python3
"""Stage a lift whose tangents are the tag-aware finite differences.

``period_doubling/export_latent_lifts.py`` writes, for a regime base ``B``,

    B_positions.csv        latent positions
    B_tangents.csv         encoder pushforward (JVP) of the physical tangents
    B_tangents_fdta.csv    tag-aware finite differences of the positions

and ``chyll_v2/cycling_signature/julia/run_subsegments.jl`` always reads
``<base>_positions.csv`` and ``<base>_tangents.csv``. This script copies the
positions and the finite-difference tangents of ``--src-dir`` into
``--out-dir`` as ``<out-base>_positions.csv`` and ``<out-base>_tangents.csv``,
so that the unchanged Julia driver runs on finite-difference directions. The
exporter and its output are not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src-dir", type=Path, required=True)
    parser.add_argument("--src-base", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-base", required=True)
    args = parser.parse_args()

    src_dir = args.src_dir.resolve()
    out_dir = args.out_dir.resolve()
    if src_dir == out_dir:
        raise SystemExit("--out-dir must differ from --src-dir")
    src_pos = src_dir / f"{args.src_base}_positions.csv"
    src_tan = src_dir / f"{args.src_base}_tangents_fdta.csv"
    for path in (src_pos, src_tan):
        if not path.is_file():
            raise SystemExit(f"missing source file: {path}")
    n_pos, n_tan = count_rows(src_pos), count_rows(src_tan)
    if n_pos != n_tan:
        raise SystemExit(f"row mismatch: {n_pos} positions, {n_tan} tangents")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pos = out_dir / f"{args.out_base}_positions.csv"
    out_tan = out_dir / f"{args.out_base}_tangents.csv"
    shutil.copyfile(src_pos, out_pos)
    shutil.copyfile(src_tan, out_tan)
    provenance = {
        "tangents": "tag-aware finite differences of the latent positions",
        "samples": n_pos,
        "positions": {"source": str(src_pos), "copy": str(out_pos), "sha256": sha256(out_pos)},
        "tangents_file": {"source": str(src_tan), "copy": str(out_tan), "sha256": sha256(out_tan)},
    }
    (out_dir / f"{args.out_base}_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"wrote {out_pos}")
    print(f"wrote {out_tan} ({n_pos} samples, from {src_tan.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
