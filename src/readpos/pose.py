"""Orientation from body pose, field of view, and the tracking-only orientation fallback.

Angles are radians in the pitch frame: 0 = +x, counter-clockwise positive, range (-pi, pi].
* Head yaw  = ears' midpoint -> nose (ground plane).
* Torso yaw = left->right shoulder axis rotated +90 deg (shoulder normal, pointing forward).
* Hip yaw   = same construction on the hips.

Uncertainty: SkillCorner's `p90_mae_cm` is the radius holding 90% of 3D errors. For an isotropic
3D Gaussian that radius is 2.5003 sigma (Maxwell), so sigma per axis = p90 / 2.5003.
Pose error is temporally smooth (frame-to-frame head-yaw noise ~2 deg), so Monte Carlo noise
should be shared across the frames of one window (`sample_yaw(noise=...)`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

P90_TO_SIGMA = 1.0 / 2.5003
MIN_HEAD_VEC_M = 0.02
SHOULDER_WIDTH_M = (0.15, 0.60)
HIP_WIDTH_M = (0.10, 0.50)
HEAD_JOINTS = ("nose", "lEar", "rEar")
TORSO_JOINTS = ("lShoulder", "rShoulder")
HIP_JOINTS = ("lHip", "rHip")


def wrap(a):
    """Wrap angles to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(a, float), 2 * np.pi)


def _xy(df: pd.DataFrame, j: str) -> np.ndarray:
    return df[[f"{j}_x", f"{j}_y"]].to_numpy(float)


def _head(nose, lear, rear):
    v = nose - (lear + rear) / 2
    yaw = np.arctan2(v[..., 1], v[..., 0])
    return np.where(np.hypot(v[..., 0], v[..., 1]) >= MIN_HEAD_VEC_M, yaw, np.nan)


def _axis_normal(left, right, width_range):
    d = right - left
    yaw = np.arctan2(d[..., 0], -d[..., 1])
    w = np.hypot(d[..., 0], d[..., 1])
    return np.where((w >= width_range[0]) & (w <= width_range[1]), yaw, np.nan)


def _torso(lsh, rsh):
    return _axis_normal(lsh, rsh, SHOULDER_WIDTH_M)


def _quality(df: pd.DataFrame, joints, max_err_cm: float) -> np.ndarray:
    errs = df[[f"{j}_err" for j in joints]].to_numpy(float)
    return np.all(errs <= max_err_cm, axis=1)  # NaN (missing joint) -> False


def facing(df: pd.DataFrame, max_err_cm: float = 15.0) -> pd.DataFrame:
    """Point estimates `head_yaw`, `torso_yaw`, `hip_yaw` (NaN where gated out)."""
    out = pd.DataFrame(index=df.index)
    h = _head(_xy(df, "nose"), _xy(df, "lEar"), _xy(df, "rEar"))
    out["head_yaw"] = np.where(_quality(df, HEAD_JOINTS, max_err_cm), h, np.nan)
    t = _torso(_xy(df, "lShoulder"), _xy(df, "rShoulder"))
    out["torso_yaw"] = np.where(_quality(df, TORSO_JOINTS, max_err_cm), t, np.nan)
    if all(f"{j}_x" in df for j in HIP_JOINTS):
        hp = _axis_normal(_xy(df, "lHip"), _xy(df, "rHip"), HIP_WIDTH_M)
        out["hip_yaw"] = np.where(_quality(df, HIP_JOINTS, max_err_cm), hp, np.nan)
    return out


def sample_yaw(df: pd.DataFrame, kind: str = "head", n_draws: int = 200,
               rng: np.random.Generator | None = None, max_err_cm: float = 15.0,
               noise: np.ndarray | None = None) -> np.ndarray:
    """Monte Carlo yaw draws, shape (len(df), n_draws). Joint xy ~ N(obs, sigma^2 I).

    `noise`: optional standard-normal array (n_draws, n_joints, 2) shared by every row, i.e. an
    error that persists over frames instead of being redrawn per frame.
    """
    rng = rng or np.random.default_rng(0)
    joints = HEAD_JOINTS if kind == "head" else TORSO_JOINTS
    if noise is not None:
        n_draws = noise.shape[0]
    pts = []
    for k, j in enumerate(joints):
        xy = _xy(df, j)[:, None, :]
        sigma = (df[f"{j}_err"].to_numpy(float) / 100.0 * P90_TO_SIGMA)[:, None, None]
        z = (noise[None, :, k, :] if noise is not None
             else rng.standard_normal((len(df), n_draws, 2)))
        pts.append(xy + z * sigma)
    draws = _head(*pts) if kind == "head" else _torso(*pts)
    draws[~_quality(df, joints, max_err_cm)] = np.nan
    return draws


def circ_std(draws: np.ndarray, axis: int = -1) -> np.ndarray:
    """Circular standard deviation (radians), ignoring NaNs."""
    c = np.nanmean(np.cos(draws), axis=axis)
    s = np.nanmean(np.sin(draws), axis=axis)
    r = np.clip(np.hypot(c, s), 1e-12, 1.0)
    return np.sqrt(-2 * np.log(r))


def angular_velocity(yaw: np.ndarray, fps: float, lag_s: float = 0.5) -> np.ndarray:
    """Backward (causal) angular velocity in rad/s over `lag_s`; NaN where history is missing."""
    yaw = np.asarray(yaw, float)
    k = max(1, int(round(lag_s * fps)))
    out = np.full_like(yaw, np.nan)
    out[k:] = wrap(yaw[k:] - yaw[:-k]) * fps / k
    return out


def velocity_yaw(vx, vy, min_speed: float = 1.0) -> np.ndarray:
    """Tracking-only orientation proxy: direction of travel, NaN below `min_speed` (m/s)."""
    vx, vy = np.asarray(vx, float), np.asarray(vy, float)
    return np.where(np.hypot(vx, vy) >= min_speed, np.arctan2(vy, vx), np.nan)


# ---------------------------------------------------------------------------------------------
# Field of view


@dataclass(frozen=True)
class FOV:
    """Two-zone cone: +/- `focus_deg` = attended, +/- `peripheral_deg` = peripheral."""

    focus_deg: float = 60.0
    peripheral_deg: float = 100.0


def bearing(from_xy: np.ndarray, to_xy: np.ndarray) -> np.ndarray:
    d = np.asarray(to_xy, float) - np.asarray(from_xy, float)
    return np.arctan2(d[..., 1], d[..., 0])


def off_axis(observer_xy, yaw, target_xy) -> np.ndarray:
    """|angle| between the observer's facing and the direction to the target (radians)."""
    return np.abs(wrap(bearing(observer_xy, target_xy) - np.asarray(yaw, float)))


def view_zone(observer_xy, yaw, target_xy, fov: FOV = FOV()) -> np.ndarray:
    """0 = focus, 1 = peripheral, 2 = unseen (behind), -1 = unknown orientation (NaN yaw)."""
    off = off_axis(observer_xy, yaw, target_xy)
    z = np.where(off <= np.radians(fov.focus_deg), 0,
                 np.where(off <= np.radians(fov.peripheral_deg), 1, 2))
    return np.where(np.isnan(off), -1, z)
