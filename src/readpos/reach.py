"""Reachable sets for defenders (Layer 3, step 1-2).

Motion model (point mass, as in pitch-control work): during a reaction delay `tau` the player
keeps their current velocity, reaching r = p0 + v0 * tau. From r they run straight at the
target, starting at the component of v0 towards it (s0, clipped to [0, v_max]), accelerating
at `a_max` up to `v_max`. Closed form: t = tau + t_accelerate (+ t_cruise if the distance is
longer than the acceleration phase). `reachable` means t(p) <= horizon.

Perception cost: if the threat is outside the defender's field of view, the reaction delay
grows by `unseen_delay_s` (the defender first has to turn / notice), shrinking the set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReachParams:
    v_max: float = 7.0  # m/s; per-player priors can replace this (physical aggregates)
    a_max: float = 4.0  # m/s^2
    reaction_s: float = 0.2  # baseline reaction when the threat is seen
    unseen_delay_s: float = 0.35  # extra delay when unseen; swept 0.2-0.5 s in sensitivity


def time_to_reach(p0, v0, targets, params: ReachParams = ReachParams(),
                  extra_delay_s: float | np.ndarray = 0.0) -> np.ndarray:
    """Time (s) for a player at p0 with velocity v0 to reach each target point.

    p0, v0: (2,); targets: (..., 2). Returns (...,).
    """
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
    tau = params.reaction_s + np.asarray(extra_delay_s, float)
    r = p0 + v0 * np.asarray(tau)[..., None] if np.ndim(tau) else p0 + v0 * tau
    d = np.linalg.norm(np.asarray(targets, float) - r, axis=-1)
    # component of current velocity towards the target gives a head start
    u = np.asarray(targets, float) - r
    with np.errstate(invalid="ignore", divide="ignore"):
        s0 = np.clip(np.sum(u * v0, axis=-1) / np.where(d > 0, d, 1.0), 0.0, params.v_max)
    t_acc = (params.v_max - s0) / params.a_max
    d_acc = (params.v_max**2 - s0**2) / (2 * params.a_max)
    # if the distance is covered while still accelerating: s0 t + a t^2 / 2 = d
    t_short = (-s0 + np.sqrt(s0**2 + 2 * params.a_max * d)) / params.a_max
    t_long = t_acc + (d - d_acc) / params.v_max
    return tau + np.where(d <= d_acc, t_short, t_long)


def reachable_mask(p0, v0, grid_xy, horizon_s: float = 1.0,
                   params: ReachParams = ReachParams(), unseen: bool = False) -> np.ndarray:
    """Boolean mask over `grid_xy` (..., 2) of points reachable within `horizon_s`."""
    extra = params.unseen_delay_s if unseen else 0.0
    return time_to_reach(p0, v0, grid_xy, params, extra) <= horizon_s


def local_grid(p0, radius_m: float = 8.0, step_m: float = 0.5) -> np.ndarray:
    """Square grid of candidate positions around p0, shape (n, 2)."""
    ax = np.arange(-radius_m, radius_m + 1e-9, step_m)
    gx, gy = np.meshgrid(ax, ax)
    return np.stack([gx.ravel(), gy.ravel()], axis=1) + np.asarray(p0, float)
