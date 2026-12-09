"""Run ``analyze.py`` with the learned encoder evaluated in double precision.

Why. The topology part refines each arc and bridge until every fine d_C step is at most delta / 4, and the unit directions U are finite differences of the encoded samples. With the encoder in float32 (``LoadedModel.encode``), the encoding noise is about 2e-7, so a finite-difference direction at sample spacing of order 1e-4 carries noise of order 1e-2 and the refinement does not converge: the d_C steps grow with every round until two consecutive encodings coincide and ``_unit_fd`` raises "zero finite difference inside a piece". This happened on the archived phi007 and phi_1 models at the full resolution of 3000 samples per stride (2026-11-18, reference run, ``reference_archived_2026-11-18``). At the test resolution (600 per stride) the threshold delta / 4 is five times larger and the problem did not appear.

Superseded (second check, 2026-11-18). Do not use this file for reported numbers. Use ``analyze_checked.py``, which imports ``analyze_reviewed.py`` and adds two corrections. This wrapper is kept unchanged in its code so that the provisional run ``reference_archived_f64_2026-11-18`` stays reproducible. Its known defects: the seam Jacobian-vector products are not float64 (``analyze._jvp`` builds float32 inputs and ``_encoder_torch64`` casts the output back to float32), the rank scan can stop at the edge budget below h (``ex3_topology.tube_analysis``), and a stage at t = h can be stated for a scan that stopped below h (``analyze.stages_resolved``).

What this wrapper changes. Only the numerical precision of ``LoadedModel.encode`` and ``decode``: the networks are cast to float64 (the float32 weights are represented exactly, encoder and decoder only) and the inputs are not rounded to float32. No rule of the analysis (metric, sampling, tubes, thresholds) changes. ``analyze.py`` and ``ex3_models.py`` are not modified. The change touches every part that calls ``encode`` (fit, chart, topology). The Jacobian-vector products of the seam part run the float64 networks on float32-rounded inputs and return float32 (effect on the reference arm at most 6.5e-8 rad in the seam angles).

Usage: same arguments as ``analyze.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import ex3_models  # noqa: E402

_orig_init = ex3_models.LoadedModel.__init__


def _init64(self, *a, **k):
    _orig_init(self, *a, **k)
    # Only the encoder and the decoder are cast; the latent field keeps its own dtype handling in analyze.py.
    self.nets.encoder.double()
    self.nets.decoder.double()


def _encoder_torch64(self, x_psi_aug, phi):
    """Same as ``LoadedModel.encoder_torch`` but the network runs in float64; the output has the input's dtype."""
    if self.coords == "theta":
        shift = torch.zeros(x_psi_aug.shape[-1], dtype=x_psi_aug.dtype)
        shift[:2] = phi
        x_psi_aug = x_psi_aug - shift
    return self.nets.encoder(x_psi_aug.double()).to(x_psi_aug.dtype)


@torch.no_grad()
def _encode64(self, x_psi_aug: np.ndarray, phi: float, batch: int = 65536) -> np.ndarray:
    x = self.to_input(x_psi_aug, phi)
    flat = x.reshape(-1, x.shape[-1])
    out = []
    for i in range(0, len(flat), batch):
        out.append(self.nets.encoder(torch.as_tensor(flat[i:i + batch], dtype=torch.float64)).numpy())
    z = np.concatenate(out) if out else np.zeros((0, self.cfg.latent_dim))
    return z.reshape(*x.shape[:-1], z.shape[-1])


@torch.no_grad()
def _decode64(self, z: np.ndarray, phi: float) -> np.ndarray:
    x = self.nets.decoder(torch.as_tensor(z, dtype=torch.float64)).numpy()
    return self.from_output(x, phi)


ex3_models.LoadedModel.__init__ = _init64
ex3_models.LoadedModel.encode = _encode64
ex3_models.LoadedModel.encoder_torch = _encoder_torch64
ex3_models.LoadedModel.decode = _decode64

if __name__ == "__main__":
    raise SystemExit(analyze.main())
