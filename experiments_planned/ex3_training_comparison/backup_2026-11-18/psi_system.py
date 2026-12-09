"""Compass gait in slope-relative angles for the Example 3 training comparison.

Coordinates. ``psi_i = theta_i + phi`` for both leg angles, velocities unchanged. The relaxed state is ``(psi_ns, psi_s, dpsi_ns, dpsi_s, s)``.

The hybrid data that every slope shares are written once, as module functions without a slope argument:

- guard function ``guard_psi``: ``psi_ns + psi_s`` when ``psi_ns - psi_s > 0.01``, else the sentinel ``+1`` (the chyll_v2 rule translated, so that the event logic of ``BaseHybridSystem`` is unchanged), crossed downward;
- reset ``reset_psi``: leg swap and the angular-momentum velocity map in ``cos(psi_s - psi_ns)``. It is the formula of ``CompassGait.reset_map``, which never reads ``phi``; it is applied to ``psi`` (identity proved in ``psi_coordinates_check.py``);
- mass and Coriolis matrices ``mass_coriolis_psi``, functions of ``psi_s - psi_ns`` and the velocities only.

Only the gravity vector ``gravity_psi(psi, phi)`` takes the slope. ``PsiCompassGait`` is a subclass of the chyll_v2 ``CompassGait`` that overrides the vector field, the guard and the reset with these functions, so that ``BaseHybridSystem.tau_step`` (the mapping-cylinder semiflow) and the data pipeline run unchanged in ``psi``. Initial conditions are drawn by the parent sampler (the slope records of ``compass_gait_slope_configs.py`` and the canonical limit-cycle rule, with the same random draws) and translated to ``psi``.

Data filters (provisional choices, decisions 2 and 3 of the psi check, see the note ``Ex3-training-comparison.md``):

- divergence filter ``max |theta| <= 1.5`` in absolute angles, the chyll_v2 rule (``divergence_filter="theta"``); ``"psi"`` uses ``max |psi| <= 1.5``;
- off-guard filter (new, opt-in, on by default here): a trajectory is rejected if any cylinder sample (``s > 0``) has ``|psi_ns + psi_s| > OFF_GUARD_TOL`` or ``psi_ns - psi_s <= SIDE_MARGIN``. This removes the spurious impacts of the sentinel guard documented in the psi check (finding 8);
- a trajectory that still fails after ``ic_max_retries`` redraws is dropped and counted, not kept (chyll_v2 keeps it).

Nothing in chyll_v2 is modified.
"""
from __future__ import annotations

import dataclasses
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.systems.base import Trajectory  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait_slope_configs import (  # noqa: E402
    GOSWAMI_COMPASS_SLOPE_CONFIGS,
    CompassGaitSlopeConfig,
)

SIDE_THRESHOLD = 0.01        # side condition of the guard, as in chyll_v2
OFF_GUARD_TOL = 1e-6         # |psi_ns + psi_s| allowed on a cylinder sample
SIDE_MARGIN = 0.0            # cylinder samples must have psi_ns - psi_s > SIDE_MARGIN + SIDE_THRESHOLD
DIVERGENCE_BOUND = 1.5       # ic_max_theta of chyll_v2

# Physical parameters (chyll_v2 CompassGait defaults, Goswami).
PARAMS = dict(m=5.0, m_H=10.0, l=1.0, a=0.5, b=0.5, g=9.81)


# ----------------------------------------------------------------------
# Slopes of the experiment
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SlopeSpec:
    """One slope of the experiment and its initial-condition rule.

    ``source`` is ``"limit_cycle"`` (the canonical ``phi007`` rule of chyll_v2: the fixed state ``psi = (-0.27, 0.27, -0.38, -1.09)`` plus ``N(0, ic_sigma)`` in all four coordinates, not projected) or the label of a slope record in ``GOSWAMI_COMPASS_SLOPE_CONFIGS``.
    """

    label: str
    phi: float
    phi_deg: float
    source: str
    ic_sigma: float
    archived_run: str          # archived per-slope model (reference arm, absolute angles)
    e4_regime: str | None      # E4 regime with exact orbits at this slope
    expected_period: int | None


SLOPES: tuple[SlopeSpec, ...] = (
    SlopeSpec("phi007", 0.07, math.degrees(0.07), "limit_cycle", 0.03, "compass_gait_phi007", None, 1),
    SlopeSpec("phi_1", math.radians(4.75), 4.75, "phi_1", 0.005, "compass_gait_phi_1_4.75deg", "period2", 2),
    SlopeSpec("phi_2", math.radians(5.00), 5.00, "phi_2", 0.0025, "compass_gait_phi_2_5deg", "period4", 4),
    SlopeSpec("phi_3", math.radians(5.02), 5.02, "phi_3", 0.0025, "compass_gait_phi_3_5.02deg", "period8", 8),
    SlopeSpec("phi_4_cloud", math.radians(5.20), 5.20, "phi_4_cloud", 0.0, "compass_gait_phi_4_cloud_5.2deg", "chaos", None),
)
SLOPE_BY_LABEL = {s.label: s for s in SLOPES}
SLOPE_ORDER = tuple(s.label for s in SLOPES)


def slope_config_absolute(label: str) -> CompassGaitSlopeConfig | None:
    """The chyll_v2 slope record with an absolute cloud path (the stored path is relative to ``code/``)."""
    spec = SLOPE_BY_LABEL[label]
    if spec.source == "limit_cycle":
        return None
    cfg = GOSWAMI_COMPASS_SLOPE_CONFIGS[spec.source]
    if cfg.sampling_cloud_path:
        cfg = dataclasses.replace(cfg, sampling_cloud_path=str(CODE_ROOT / cfg.sampling_cloud_path))
    if abs(cfg.phi - spec.phi) > 0 or cfg.ic_sigma != spec.ic_sigma:
        raise ValueError(f"slope record {spec.source} does not match the experiment spec")
    return cfg


# ----------------------------------------------------------------------
# Coordinate change
# ----------------------------------------------------------------------


def shift_vector(phi: float, dim: int = 4) -> np.ndarray:
    """``(phi, phi, 0, 0)`` padded with zeros to ``dim`` (5 for relaxed states)."""
    v = np.zeros(dim)
    v[:2] = phi
    return v


def theta_to_psi(x: np.ndarray, phi: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x + shift_vector(phi, x.shape[-1])


def psi_to_theta(x: np.ndarray, phi: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - shift_vector(phi, x.shape[-1])


# ----------------------------------------------------------------------
# Shared hybrid data (no slope argument)
# ----------------------------------------------------------------------


def guard_psi(x: np.ndarray) -> float:
    """Guard function in psi, shared by all slopes."""
    if x[0] - x[1] > SIDE_THRESHOLD:
        return float(x[0] + x[1])
    return 1.0


def mass_coriolis_psi(q: np.ndarray, dq: np.ndarray, p: dict = PARAMS):
    """``M(psi)`` and ``N(psi, dpsi)``; the formulas of ``CompassGait._get_matrices`` in the difference ``psi_s - psi_ns``."""
    m, m_H, a, b, l = p["m"], p["m_H"], p["a"], p["b"], p["l"]
    d = q[1] - q[0]
    M = np.empty((2, 2))
    M[0, 0] = m * b**2
    M[0, 1] = -m * l * b * np.cos(d)
    M[1, 0] = M[0, 1]
    M[1, 1] = (m_H + m) * l**2 + m * a**2
    N = np.zeros((2, 2))
    N[0, 1] = m * l * b * np.sin(d) * dq[1]
    N[1, 0] = -m * l * b * np.sin(d) * dq[0]
    return M, N


def gravity_psi(q: np.ndarray, phi: float, p: dict = PARAMS) -> np.ndarray:
    """Gravity vector, the only slope-dependent term: ``G(psi; phi) = G_theta(psi - phi)``."""
    m, m_H, a, b, l, g = p["m"], p["m_H"], p["a"], p["b"], p["l"], p["g"]
    return np.array([
        m * b * g * np.sin(q[0] - phi),
        -(m_H * l + m * a + m * l) * g * np.sin(q[1] - phi),
    ])


def vector_field_psi(x: np.ndarray, phi: float, p: dict = PARAMS) -> np.ndarray:
    q = x[:2]
    dq = x[2:4]
    M, N = mass_coriolis_psi(q, dq, p)
    ddq = np.linalg.solve(M, -(N @ dq + gravity_psi(q, phi, p)))
    return np.array([dq[0], dq[1], ddq[0], ddq[1]])


_RESET_HELPER = CompassGait(phi=0.0)


def reset_psi(g: np.ndarray) -> np.ndarray:
    """Impact map in psi, shared by all slopes: ``CompassGait.reset_map`` (which never reads ``phi``) applied to psi."""
    return _RESET_HELPER.reset_map(np.asarray(g, dtype=np.float64))


# ----------------------------------------------------------------------
# The system
# ----------------------------------------------------------------------


class PsiCompassGait(CompassGait):
    """chyll_v2 ``CompassGait`` with states in psi. Only ``base_vector_field`` reads ``self.phi``."""

    name = "compass_gait_psi"

    def __init__(
        self,
        label: str,
        *,
        divergence_filter: str = "theta",
        off_guard_filter: bool = True,
        drop_failed: bool = True,
        ic_max_retries: int = 10,
    ):
        spec = SLOPE_BY_LABEL[label]
        if divergence_filter not in ("theta", "psi"):
            raise ValueError("divergence_filter must be 'theta' or 'psi'")
        slope_cfg = slope_config_absolute(label)
        if slope_cfg is None:
            super().__init__(phi=spec.phi, ic_mode="limit_cycle", ic_sigma=spec.ic_sigma,
                             ic_max_retries=ic_max_retries)
        else:
            super().__init__(slope_config=slope_cfg, ic_max_retries=ic_max_retries)
        if self.phi != spec.phi:
            raise ValueError("phi mismatch")
        self.spec = spec
        self.divergence_filter = divergence_filter
        self.off_guard_filter = off_guard_filter
        self.drop_failed = drop_failed
        self.last_generation_report: dict | None = None

    # --- physics in psi --------------------------------------------------

    def base_vector_field(self, x: np.ndarray) -> np.ndarray:
        return vector_field_psi(x, self.phi)

    def is_guard_hit(self, t: float, x: np.ndarray) -> float:
        return guard_psi(x)

    def reset_map(self, g: np.ndarray) -> np.ndarray:
        return reset_psi(g)

    # --- initial conditions ------------------------------------------------

    def sample_initial_condition(self, rng: np.random.Generator) -> np.ndarray:
        """Parent sampler (absolute angles, same random draws), translated to psi."""
        x_theta = super().sample_initial_condition(rng)
        return theta_to_psi(x_theta, self.phi)

    # --- filters -------------------------------------------------------------

    def trajectory_status(self, traj: Trajectory) -> str:
        """``"ok"``, ``"divergent"`` or ``"off_guard"``."""
        q = traj.states[:, :2]
        if self.divergence_filter == "theta":
            bound = np.max(np.abs(q - self.phi))
        else:
            bound = np.max(np.abs(q))
        if not bound <= DIVERGENCE_BOUND:
            return "divergent"
        if self.off_guard_filter:
            cyl = traj.states[:, 4] > 0.0
            if np.any(cyl):
                c = traj.states[cyl]
                if np.any(np.abs(c[:, 0] + c[:, 1]) > OFF_GUARD_TOL) or np.any(
                    c[:, 0] - c[:, 1] <= SIDE_THRESHOLD + SIDE_MARGIN
                ):
                    return "off_guard"
        return "ok"

    def _trajectory_is_bounded(self, traj: Trajectory) -> bool:
        return self.trajectory_status(traj) == "ok"

    def generate_dataset(self, n_trajectories, tau, n_steps, seed=0, rtol=1e-8, atol=1e-10):
        """The loop of ``CompassGait.generate_dataset`` with the filters above and a report."""
        rng = np.random.default_rng(seed)
        out = []
        n_attempts = 0
        discarded = {"divergent": 0, "off_guard": 0}
        dropped = 0
        t0 = time.time()
        for _ in range(n_trajectories):
            for _retry in range(self.ic_max_retries + 1):
                n_attempts += 1
                ic = self.sample_initial_condition(rng)
                traj = self.generate_trajectory(ic, tau=tau, n_steps=n_steps, rtol=rtol, atol=atol)
                status = self.trajectory_status(traj)
                if status == "ok":
                    out.append(traj)
                    break
                discarded[status] += 1
            else:
                if self.drop_failed:
                    dropped += 1
                else:
                    out.append(traj)
        self.last_generation_report = {
            "n_requested": n_trajectories,
            "n_kept": len(out),
            "n_attempts": n_attempts,
            "n_discarded_divergent": discarded["divergent"],
            "n_discarded_off_guard": discarded["off_guard"],
            "n_dropped_after_retries": dropped,
            "seconds": time.time() - t0,
        }
        print(f"[psi_system] {self.spec.label}: {self.last_generation_report}", flush=True)
        return out


__all__ = [
    "SLOPES", "SLOPE_BY_LABEL", "SLOPE_ORDER", "SlopeSpec", "PsiCompassGait",
    "guard_psi", "reset_psi", "vector_field_psi", "gravity_psi", "mass_coriolis_psi",
    "theta_to_psi", "psi_to_theta", "shift_vector", "PARAMS",
]
