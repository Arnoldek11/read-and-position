"""Kinematics and attacking-direction normalisation on the 10 fps tracking clock.

Coordinates: metres, origin at the pitch centre (SkillCorner native).
Normalisation is a 180 deg rotation (x, y) -> (-x, -y), the same convention SkillCorner uses for
dynamic-event coordinates, so normalised tracking and event x/y live in the same frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

TRACKING_FPS = 10


def add_kinematics(df: pd.DataFrame, window: int = 7, poly: int = 2,
                   fps: int = TRACKING_FPS) -> pd.DataFrame:
    """Savitzky-Golay smoothed velocity/acceleration per player over contiguous frame runs.

    Centred window (0.3 s either side). NOTE for leakage: smoothed velocity at t uses frames up
    to t + 3. Use `causal_velocity` for any feature that feeds the next-action model.
    Runs shorter than `window` fall back to finite differences.
    """
    df = df.sort_values(["player_id", "frame"]).reset_index(drop=True)
    out = np.full((len(df), 4), np.nan)
    new_run = ((df.player_id != df.player_id.shift()) | (df.frame.diff() != 1)).to_numpy()
    starts = np.flatnonzero(new_run)
    ends = np.r_[starts[1:], len(df)]
    xy = df[["x", "y"]].to_numpy(float)
    dt = 1.0 / fps
    for s, e in zip(starts, ends, strict=True):
        seg = xy[s:e]
        n = len(seg)
        if n >= window:
            v = savgol_filter(seg, window, poly, deriv=1, delta=dt, axis=0)
            a = savgol_filter(seg, window, poly, deriv=2, delta=dt, axis=0)
        elif n >= 2:
            v = np.gradient(seg, dt, axis=0)
            a = np.gradient(v, dt, axis=0) if n >= 3 else np.zeros_like(seg)
        else:
            v = a = np.zeros_like(seg)
        out[s:e, :2], out[s:e, 2:] = v, a
    df["vx"], df["vy"], df["ax"], df["ay"] = out.T
    df["speed"] = np.hypot(df.vx, df.vy)
    return df


def causal_velocity(df: pd.DataFrame, lag: int = 3, fps: int = TRACKING_FPS) -> pd.DataFrame:
    """Backward-difference velocity over `lag` frames: uses only frames <= t (leakage-safe).

    Adds `cvx`, `cvy`, `cspeed`. NaN where the player has no frame t - lag.
    """
    df = df.sort_values(["player_id", "frame"]).reset_index(drop=True)
    g = df.groupby("player_id", sort=False)
    dx, dy, dfr = g.x.diff(lag), g.y.diff(lag), g.frame.diff(lag)
    ok = dfr == lag
    df["cvx"] = np.where(ok, dx * fps / lag, np.nan)
    df["cvy"] = np.where(ok, dy * fps / lag, np.nan)
    df["cspeed"] = np.hypot(df.cvx, df.cvy)
    return df


VECTOR_COLS = (("x", "y"), ("vx", "vy"), ("ax", "ay"), ("cvx", "cvy"),
               ("ball_x", "ball_y"))


def possession_sign(ball: pd.DataFrame, meta) -> pd.Series:
    """Per frame: +1 if the team in possession attacks +x, -1 if -x, 0 if nobody has the ball."""
    team = ball.poss_group.map({"home team": meta.home_team_id, "away team": meta.away_team_id})
    sign = [meta.attack_dir(int(t), int(p)) if pd.notna(t) and pd.notna(p) else 0
            for t, p in zip(team, ball.period, strict=True)]
    return pd.Series(sign, index=ball.frame.to_numpy(), name="poss_sign")


def normalise_direction(df: pd.DataFrame, sign: pd.Series | np.ndarray) -> pd.DataFrame:
    """Rotate every vector column by `sign` (+1 keep, -1 rotate 180 deg).

    `sign` is either a Series indexed by frame (see `possession_sign`) or an array aligned with
    `df`. Rows with sign 0 (no possession) are left unrotated and flagged `poss_sign == 0`.
    """
    df = df.copy()
    s = (df.frame.map(sign).fillna(0).to_numpy() if isinstance(sign, pd.Series)
         else np.asarray(sign))
    df["poss_sign"] = s.astype(int)
    m = np.where(s == 0, 1, s)
    for cx, cy in VECTOR_COLS:
        if cx in df and cy in df:
            df[cx] = df[cx] * m
            df[cy] = df[cy] * m
    return df
