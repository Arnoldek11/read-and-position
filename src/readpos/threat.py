"""Expected threat conceded (Layer 2).

    ETC(t) = sum_c P(c | t) * S_c(defenders) * value_c

* P(c | t): next-action probabilities from Layer 1 (fixed in the counterfactual).
* Pass to teammate c: S_c = P(pass completed | defender positions), value_c = V(receiver spot).
* Shot: S_c = 1, value_c = xG(distance, angle, defenders blocking the goal mouth).
Units: expected goals. Coordinates: attacking frame (team in possession attacks +x, goal at
x = L/2), as produced by `readpos.features`.

Every defender-dependent term is a closed-form function of static defender positions, so moving
one defender (Layer 3) changes ETC directly. Value V is a smoothed grid, xG and P(pass) are
small logistic models; all three are fitted on the 20 open-data matches (DECISIONS D-007).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression

GOAL_HALF_WIDTH = 3.66


# ---------------------------------------------------------------------------------------------
# Geometry


@dataclass(frozen=True)
class PassPhysics:
    ball_speed: float = 15.0  # m/s, average ground pass
    v_max: float = 7.0
    a_max: float = 4.0
    reaction_s: float = 0.2
    reach_m: float = 1.0  # a defender within this distance of the ball can play it
    n_lane: int = 12  # points sampled along the lane (excluding the passer's feet)


def static_time(defs: np.ndarray, pts: np.ndarray, ph: PassPhysics = PassPhysics()) -> np.ndarray:
    """Time for defenders standing still at `defs` (..., D, 2) to get within reach of `pts`
    (..., K, 2). Returns (..., D, K)."""
    d = np.linalg.norm(defs[..., :, None, :] - pts[..., None, :, :], axis=-1)
    d = np.maximum(d - ph.reach_m, 0.0)
    d_acc = ph.v_max**2 / (2 * ph.a_max)
    t = np.where(d <= d_acc, np.sqrt(2 * d / ph.a_max),
                 ph.v_max / ph.a_max + (d - d_acc) / ph.v_max)
    return ph.reaction_s + t


def pass_margins(src: np.ndarray, dst: np.ndarray, defs: np.ndarray,
                 ph: PassPhysics = PassPhysics()) -> tuple[np.ndarray, np.ndarray]:
    """(lane margin, receiver margin) in seconds; > 0 means the ball gets there first.

    src, dst: (..., 2); defs: (..., D, 2) with NaN padding allowed. Lane margin = min over
    defenders and lane points of (defender time - ball time); receiver margin = same at `dst`.
    """
    u = np.linspace(1.0 / ph.n_lane, 1.0, ph.n_lane)
    pts = src[..., None, :] + u[:, None] * (dst - src)[..., None, :]  # (..., K, 2)
    length = np.linalg.norm(dst - src, axis=-1)
    t_ball = u * length[..., None] / ph.ball_speed  # (..., K)
    t_def = static_time(defs, pts, ph)  # (..., D, K)
    m = np.where(np.isnan(t_def), np.inf, t_def - t_ball[..., None, :])
    lane = np.min(m, axis=(-2, -1))
    recv = np.min(m[..., -1], axis=-1)
    return lane, recv


def n_blocking(carrier: np.ndarray, defs: np.ndarray, goal_x: float) -> np.ndarray:
    """Defenders inside the triangle carrier - post - post. carrier (..., 2), defs (..., D, 2)."""
    a = carrier[..., None, :]
    b = np.array([goal_x, GOAL_HALF_WIDTH])
    c = np.array([goal_x, -GOAL_HALF_WIDTH])

    def cross(o, q, r):
        return ((q[..., 0] - o[..., 0]) * (r[..., 1] - o[..., 1])
                - (q[..., 1] - o[..., 1]) * (r[..., 0] - o[..., 0]))
    p = defs
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    inside = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
    return np.sum(inside & ~np.isnan(p[..., 0]), axis=-1)


def shot_geometry(xy: np.ndarray, goal_x: float) -> tuple[np.ndarray, np.ndarray]:
    """(distance to goal centre, opening angle of the goal mouth) for points (..., 2)."""
    dx = goal_x - xy[..., 0]
    dist = np.hypot(dx, xy[..., 1])
    a1 = np.arctan2(GOAL_HALF_WIDTH - xy[..., 1], dx)
    a2 = np.arctan2(-GOAL_HALF_WIDTH - xy[..., 1], dx)
    return dist, np.abs(a1 - a2)


# ---------------------------------------------------------------------------------------------
# Models


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class ThreatModel:
    """xG, pass completion and value grid. Fit with `fit_threat_model`."""

    pitch_length: float = 105.0
    xg_coef: np.ndarray = field(default_factory=lambda: np.zeros(4))
    pass_coef: np.ndarray = field(default_factory=lambda: np.zeros(4))
    v_grid: RegularGridInterpolator | None = None
    physics: PassPhysics = field(default_factory=PassPhysics)

    @property
    def goal_x(self) -> float:
        return self.pitch_length / 2

    # features -> design matrices (kept in one place so fit and predict agree)
    @staticmethod
    def xg_design(dist, angle, n_block):
        return np.stack(np.broadcast_arrays(np.ones_like(dist), dist / 10.0, angle,
                                            n_block.astype(float)), axis=-1)

    @staticmethod
    def pass_design(lane, recv, length):
        return np.stack(np.broadcast_arrays(np.ones_like(length), np.clip(lane, -2, 2),
                                            np.clip(recv, -2, 2), length / 10.0), axis=-1)

    def xg(self, carrier: np.ndarray, defs: np.ndarray) -> np.ndarray:
        dist, ang = shot_geometry(carrier, self.goal_x)
        nb = n_blocking(carrier, defs, self.goal_x)
        return _sigmoid(self.xg_design(dist, ang, nb) @ self.xg_coef)

    def p_pass(self, src: np.ndarray, dst: np.ndarray, defs: np.ndarray) -> np.ndarray:
        lane, recv = pass_margins(src, dst, defs, self.physics)
        length = np.linalg.norm(dst - src, axis=-1)
        return _sigmoid(self.pass_design(lane, recv, length) @ self.pass_coef)

    def value(self, xy: np.ndarray) -> np.ndarray:
        x = np.clip(xy[..., 0], -self.goal_x, self.goal_x)
        y = np.clip(np.abs(xy[..., 1]), 0, 34.0)
        return self.v_grid(np.stack([x, y], axis=-1))


def fit_xg(shots: pd.DataFrame) -> np.ndarray:
    """shots: dist, angle, n_block, goal (0/1)."""
    X = ThreatModel.xg_design(shots.dist.to_numpy(), shots.angle.to_numpy(),
                              shots.n_block.to_numpy())
    lr = LogisticRegression(C=10.0, fit_intercept=False, max_iter=1000)
    return lr.fit(X, shots.goal).coef_.ravel()


def fit_pass(passes: pd.DataFrame) -> np.ndarray:
    """passes: lane, recv, length, success (0/1)."""
    X = ThreatModel.pass_design(passes.lane.to_numpy(), passes.recv.to_numpy(),
                                passes.length.to_numpy())
    lr = LogisticRegression(C=10.0, fit_intercept=False, max_iter=1000)
    return lr.fit(X, passes.success).coef_.ravel()


def fit_value_grid(x: np.ndarray, y: np.ndarray, target: np.ndarray, pitch_length: float = 105.0,
                   cell_m: float = 5.0, sigma_cells: float = 1.0) -> RegularGridInterpolator:
    """Smoothed mean of `target` on an (x, |y|) grid; bilinear interpolation between cells."""
    half = pitch_length / 2
    xe = np.linspace(-half, half, int(round(pitch_length / cell_m)) + 1)
    ye = np.linspace(0, 34.0, int(round(34.0 / cell_m)) + 1)
    s, _, _ = np.histogram2d(x, np.abs(y), [xe, ye], weights=target)
    n, _, _ = np.histogram2d(x, np.abs(y), [xe, ye])
    s = gaussian_filter(s, sigma_cells, mode="nearest")
    n = gaussian_filter(n, sigma_cells, mode="nearest")
    grid = s / np.maximum(n, 1e-9)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    return RegularGridInterpolator((xc, yc), grid, bounds_error=False, fill_value=None)


# ---------------------------------------------------------------------------------------------
# ETC


def etc(model: ThreatModel, p: np.ndarray, is_shot: np.ndarray, cand_xy: np.ndarray,
        carrier: np.ndarray, defs: np.ndarray) -> np.ndarray:
    """Expected threat conceded for one frame, vectorised over leading 'scenario' dims.

    p, is_shot: (C,); cand_xy: (C, 2) (shot rows ignored); carrier: (2,);
    defs: (..., D, 2), e.g. (G, D, 2) for G counterfactual defender layouts.
    Returns (...,).
    """
    lead = defs.shape[:-2]
    pas = ~is_shot.astype(bool)
    total = np.zeros(lead)
    if pas.any():
        dst = np.broadcast_to(cand_xy[pas], (*lead, int(pas.sum()), 2))
        src = np.broadcast_to(carrier, dst.shape)
        dd = np.broadcast_to(defs[..., None, :, :], (*dst.shape[:-1], *defs.shape[-2:]))
        s = model.p_pass(src, dst, dd)  # (..., Cp)
        total = total + np.sum(p[pas] * s * model.value(cand_xy[pas]), axis=-1)
    if (~pas).any():
        xg = model.xg(np.broadcast_to(carrier, (*lead, 2)), defs)
        total = total + p[~pas].sum() * xg
    return total


def threat_conceded(rows: pd.DataFrame, defenders: pd.DataFrame, model: ThreatModel,
                    pcol: str = "p") -> pd.DataFrame:
    """ETC per sampled frame. `rows`: candidate table with probabilities `pcol` (Layer 1);
    `defenders`: sample_id, x, y (attacking frame) of the defending team at that frame."""
    dgroups = {k: g[["x", "y"]].to_numpy() for k, g in defenders.groupby("sample_id")}
    out = []
    for sid, g in rows.groupby("sample_id", sort=False):
        defs = dgroups.get(sid)
        if defs is None:
            continue
        carrier = g[["c_x", "c_y"]].iloc[0].to_numpy(float)
        val = etc(model, g[pcol].to_numpy(), g.is_shot.to_numpy(),
                  g[["x", "y"]].to_numpy(float), carrier, defs)
        out.append((sid, float(val)))
    return pd.DataFrame(out, columns=["sample_id", "etc"])


# ---------------------------------------------------------------------------------------------
# Fitting on the open data


def snapshot(players: pd.DataFrame, req: pd.DataFrame) -> pd.DataFrame:
    """Every player at each requested frame, in the attacking frame of `req.team_id`.

    req: key, frame, team_id (team in possession). Returns key, player_id, x, y, is_att.
    """
    m = req[["key", "frame", "team_id"]].merge(
        players[["frame", "player_id", "team_id", "x", "y", "attack_dir"]], on="frame",
        suffixes=("_poss", ""))
    att = (m.team_id == m.team_id_poss).to_numpy()
    s = np.where(att, m.attack_dir, -m.attack_dir)
    return pd.DataFrame({"key": m.key.to_numpy(), "player_id": m.player_id.to_numpy(),
                         "x": m.x.to_numpy() * s, "y": m.y.to_numpy() * s, "is_att": att})


def _padded_defs(snap: pd.DataFrame, keys: np.ndarray, d_max: int = 11) -> np.ndarray:
    """(len(keys), d_max, 2) defender positions, NaN-padded."""
    d = snap[~snap.is_att]
    out = np.full((len(keys), d_max, 2), np.nan)
    pos = {k: i for i, k in enumerate(keys)}
    slot = d.groupby("key").cumcount().to_numpy()
    row = d.key.map(pos).to_numpy()
    ok = (slot < d_max) & ~pd.isna(row)
    out[row[ok].astype(int), slot[ok]] = d[["x", "y"]].to_numpy()[ok]
    return out


def _player_xy(snap: pd.DataFrame, keys, pids) -> np.ndarray:
    idx = snap.set_index(["key", "player_id"])[["x", "y"]]
    return idx.reindex(pd.MultiIndex.from_arrays([keys, pids])).to_numpy(float)


def match_fit_tables(match, model: ThreatModel | None = None) -> dict[str, pd.DataFrame]:
    """Shot, pass and possession-start tables for one match (attacking frame)."""
    from readpos.io import possessions

    pos = possessions(match.events)
    pos = pos[pos.frame_end.isin(match.players.frame.unique())].reset_index(drop=True)
    pos["key"] = np.arange(len(pos))
    req = pos[["key", "team_id"]].assign(frame=pos.frame_end)
    snap = snapshot(match.players, req)
    keys = pos.key.to_numpy()
    car = _player_xy(snap, keys, pos.player_id.to_numpy())
    defs = _padded_defs(snap, keys)
    gx = match.meta.pitch_length / 2

    sh = (pos.end_type == "shot").to_numpy() & ~np.isnan(car[:, 0])
    dist, ang = shot_geometry(car[sh], gx)
    shots = pd.DataFrame({"key": keys[sh], "dist": dist, "angle": ang,
                          "n_block": n_blocking(car[sh], defs[sh], gx),
                          "goal": pos.lead_to_goal[sh].fillna(False).astype(int).to_numpy()})

    pm = ((pos.end_type == "pass") & pos.target_id.notna() & pos.is_open_play
          & pos.pass_outcome.isin(["successful", "unsuccessful"])).to_numpy()
    tgt = _player_xy(snap, keys[pm], pos.target_id[pm].astype("int64").to_numpy())
    ok = ~np.isnan(tgt[:, 0]) & ~np.isnan(car[pm][:, 0])
    lane, recv = pass_margins(car[pm][ok], tgt[ok], defs[pm][ok])
    passes = pd.DataFrame({"lane": lane, "recv": recv,
                           "length": np.linalg.norm(tgt[ok] - car[pm][ok], axis=1),
                           "success": (pos.pass_outcome[pm][ok] == "successful")
                           .astype(int).to_numpy()})

    starts = pos[["key", "team_id", "frame_start", "end_type", "x_start_att", "y_start_att"]]
    starts = starts.assign(car_x=car[:, 0], car_y=car[:, 1])
    if model is not None:
        xg = np.full(len(pos), 0.0)
        xg[sh] = model.xg(car[sh], defs[sh])
        starts = starts.assign(shot_xg=xg)
    return {"shots": shots, "passes": passes, "starts": starts, "defs": defs}


def value_targets(starts: pd.DataFrame, horizon_s: float = 10.0, fps: int = 10) -> np.ndarray:
    """Sum of own-shot xG within `horizon_s` of each possession start, stopping at the first
    possession by the other team. `starts` sorted by frame_start, one match."""
    s = starts.sort_values("frame_start")
    fr, tm, xg = s.frame_start.to_numpy(), s.team_id.to_numpy(), s.shot_xg.to_numpy()
    out = np.zeros(len(s))
    for i in range(len(s)):
        j, tot = i, 0.0
        while j < len(s) and fr[j] <= fr[i] + horizon_s * fps and tm[j] == tm[i]:
            tot += xg[j]
            j += 1
        out[i] = tot
    return pd.Series(out, index=s.index).reindex(starts.index).to_numpy()


def fit_threat_model(match_ids, use_cache: bool = True) -> ThreatModel:
    """Fit xG, pass completion and value grid on `match_ids` (cached)."""
    import pickle

    from readpos.io import load_match
    from readpos.paths import cache_dir

    tag = f"threat_{len(match_ids)}_{sum(match_ids) % 100000}.pkl"
    cp = cache_dir() / tag
    if use_cache and cp.exists():
        return pickle.loads(cp.read_bytes())
    matches = [load_match(m, pose=False) for m in match_ids]
    tabs = [match_fit_tables(m) for m in matches]
    model = ThreatModel(pitch_length=float(np.mean([m.meta.pitch_length for m in matches])))
    model.xg_coef = fit_xg(pd.concat([t["shots"] for t in tabs]))
    model.pass_coef = fit_pass(pd.concat([t["passes"] for t in tabs]))
    st = []
    for m in matches:
        s = match_fit_tables(m, model)["starts"]
        s["target"] = value_targets(s)
        st.append(s)
    st = pd.concat(st)
    model.v_grid = fit_value_grid(st.x_start_att.to_numpy(), st.y_start_att.to_numpy(),
                                  st.target.to_numpy(), model.pitch_length)
    if use_cache:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_bytes(pickle.dumps(model))
    return model
