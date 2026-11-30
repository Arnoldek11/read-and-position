"""Ghost defender and Positioning Value Lost (Layer 3).

For a sampled frame t (Layer 1 probabilities fixed) and each outfield defender d (DECISIONS D-007):
  * state at t0 = t - h: position p0, velocity v0, orientation (pose head yaw, else torso yaw,
    else direction of travel; unknown -> treated as seen);
  * reachable set R(h): positions d could occupy at t (readpos.reach), plus the actual one;
  * perception: if the ball at t0 is outside the defender's field of view (> peripheral angle),
    the reaction delay grows by `unseen_delay_s`, giving the smaller set R_perc;
  * everyone else fixed; ETC(t) evaluated with d moved to every point of R (readpos.threat).

    PVL           = ETC(actual) - min_R ETC            (no perception cost)
    PVL_misplaced = ETC(actual) - min_R_perc ETC       (better spot reachable even given vision)
    PVL_unseen    = PVL - PVL_misplaced                 (only reachable had they seen it)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from readpos import pose as po
from readpos.frames import TRACKING_FPS
from readpos.reach import ReachParams, local_grid, time_to_reach
from readpos.threat import ThreatModel, etc


@dataclass(frozen=True)
class GhostConfig:
    horizon_s: float = 1.0
    grid_step_m: float = 0.5
    target_lead_s: float = 0.6  # one frame per possession, closest to this lead time
    min_p: float = 0.01  # candidates below this probability are dropped from ETC (speed)
    fov: po.FOV = field(default_factory=po.FOV)
    reach: ReachParams = field(default_factory=ReachParams)
    orientation: str = "auto"  # "auto" (pose, then velocity) | "velocity" | "none"


def select_frames(rows: pd.DataFrame, target_lead_s: float) -> pd.DataFrame:
    """One sample per possession: the lead time closest to `target_lead_s`."""
    s = rows.groupby("sample_id", sort=False)[["possession_id", "lead_s"]].first()
    s["gap"] = (s.lead_s - target_lead_s).abs()
    return s.sort_values("gap").groupby("possession_id").head(1).drop(columns="gap")


def _state(players: pd.DataFrame, frames: np.ndarray, poss_team: np.ndarray) -> pd.DataFrame:
    """Players at `frames` in the attacking frame of `poss_team` (positions and velocities)."""
    req = pd.DataFrame({"frame": frames, "poss_team": poss_team}).drop_duplicates()
    m = req.merge(players[["frame", "player_id", "team_id", "x", "y", "vx", "vy",
                           "attack_dir"]], on="frame")
    att = (m.team_id == m.poss_team).to_numpy()
    s = np.where(att, m.attack_dir, -m.attack_dir)
    for c in ("x", "y", "vx", "vy"):
        m[c] = m[c] * s
    m["is_att"] = att
    m["sign"] = s
    return m


def _orientation(match, t0: np.ndarray, pid: np.ndarray, sign: np.ndarray,
                 v0: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Facing yaw (attacking frame) at t0 and its source: pose_head, pose_torso, velocity, none."""
    yaw = np.full(len(t0), np.nan)
    src = np.full(len(t0), "none", dtype=object)
    if mode in ("auto",) and match.pose is not None:
        p = match.pose[match.pose.sync_ok]
        f = po.facing(p)
        key = pd.MultiIndex.from_arrays([p.frame.to_numpy(), p.player_id.to_numpy()])
        tab = pd.DataFrame({"head": f.head_yaw.to_numpy(), "torso": f.torso_yaw.to_numpy()},
                           index=key)
        tab = tab[~tab.index.duplicated()]
        got = tab.reindex(pd.MultiIndex.from_arrays([t0, pid]))
        rot = np.where(sign < 0, np.pi, 0.0)
        for col, name in (("head", "pose_head"), ("torso", "pose_torso")):
            v = po.wrap(got[col].to_numpy() + rot)
            fill = np.isnan(yaw) & ~np.isnan(v)
            yaw[fill], src[fill] = v[fill], name
    if mode in ("auto", "velocity"):
        v = po.velocity_yaw(v0[:, 0], v0[:, 1])
        fill = np.isnan(yaw) & ~np.isnan(v)
        yaw[fill], src[fill] = v[fill], "velocity"
    return yaw, src


def pvl(match, rows: pd.DataFrame, model: ThreatModel, pcol: str = "p",
        cfg: GhostConfig | None = None, keep_grid: bool = False) -> pd.DataFrame:
    """PVL per (selected frame, outfield defender) for one match.

    `rows`: Layer 1 candidate table of this match with probability column `pcol`.
    """
    cfg = cfg or GhostConfig()
    sel = select_frames(rows, cfg.target_lead_s)
    rows = rows[rows.sample_id.isin(sel.index)]
    first = rows.groupby("sample_id", sort=False).first()
    lag = int(round(cfg.horizon_s * TRACKING_FPS))
    t = first.frame.to_numpy()
    team = first.team_id.to_numpy()
    now = _state(match.players, t, team)
    then = _state(match.players, t - lag, team)
    gk = set(match.meta.players.player_id[match.meta.players.role == "GK"])
    ball = match.ball.set_index("frame")[["ball_x", "ball_y"]]

    out, grids = [], []
    for sid, g in rows.groupby("sample_id", sort=False):
        f, tm = int(g.frame.iloc[0]), int(g.team_id.iloc[0])
        snap = now[(now.frame == f) & (now.poss_team == tm)]
        prev = then[(then.frame == f - lag) & (then.poss_team == tm)].set_index("player_id")
        defs_df = snap[~snap.is_att].reset_index(drop=True)
        if defs_df.empty or f - lag not in ball.index:
            continue
        defs = defs_df[["x", "y"]].to_numpy(float)
        keep = g[pcol].to_numpy() >= cfg.min_p
        gg = g[keep]
        p, is_shot = gg[pcol].to_numpy(), gg.is_shot.to_numpy()
        cand, carrier = gg[["x", "y"]].to_numpy(float), g[["c_x", "c_y"]].iloc[0].to_numpy(float)
        sgn = int(g.sign.iloc[0])
        ball0 = ball.loc[f - lag].to_numpy(float) * sgn
        etc_actual = float(etc(model, p, is_shot, cand, carrier, defs))

        cands = [d for d in range(len(defs_df)) if defs_df.player_id[d] not in gk
                 and defs_df.player_id[d] in prev.index]
        if not cands:
            continue
        pids = defs_df.player_id.to_numpy()[cands]
        p0 = prev.loc[pids, ["x", "y"]].to_numpy(float)
        v0 = prev.loc[pids, ["vx", "vy"]].to_numpy(float)
        yaw, src = _orientation(match, np.full(len(pids), f - lag), pids,
                                np.full(len(pids), sgn), v0, cfg.orientation)
        zone = po.view_zone(p0, yaw, np.broadcast_to(ball0, p0.shape), cfg.fov)
        unseen = zone == 2

        for k, d in enumerate(cands):
            actual = defs[d]
            grid = local_grid(actual, cfg.reach.v_max * cfg.horizon_s + 1.0, cfg.grid_step_m)
            tt = time_to_reach(p0[k], np.nan_to_num(v0[k]), grid, cfg.reach)
            m_seen = tt <= cfg.horizon_s
            m_perc = (tt + cfg.reach.unseen_delay_s <= cfg.horizon_s) if unseen[k] else m_seen
            pts = np.vstack([actual[None], grid[m_seen]])
            perc = np.r_[True, m_perc[m_seen]]
            lay = np.repeat(defs[None], len(pts), axis=0)
            lay[:, d] = pts
            e = etc(model, p, is_shot, cand, carrier, lay)
            i_all, i_perc = int(np.argmin(e)), int(np.argmin(np.where(perc, e, np.inf)))
            pvl_all, pvl_perc = etc_actual - e[i_all], etc_actual - e[i_perc]
            out.append({
                "match_id": match.match_id, "sample_id": sid,
                "possession_id": g.possession_id.iloc[0], "frame": f,
                "lead_s": float(g.lead_s.iloc[0]), "defender_id": int(pids[k]),
                "etc_actual": etc_actual, "pvl": pvl_all, "pvl_misplaced": pvl_perc,
                "pvl_unseen": pvl_all - pvl_perc, "unseen": bool(unseen[k]),
                "orient_src": src[k], "view_zone": int(zone[k]),
                "actual_x": actual[0], "actual_y": actual[1],
                "ghost_x": pts[i_all, 0], "ghost_y": pts[i_all, 1],
                "ghost_perc_x": pts[i_perc, 0], "ghost_perc_y": pts[i_perc, 1],
                "n_reach": int(m_seen.sum()), "n_reach_perc": int(perc.sum() - 1),
            })
            if keep_grid:
                grids.append((sid, int(pids[k]), pts, e, perc))
    res = pd.DataFrame(out)
    if keep_grid:
        res.attrs["grids"] = grids
    return res


def optimal_position(match, rows: pd.DataFrame, model: ThreatModel, sample_id: int,
                     defender_id: int, pcol: str = "p", cfg: GhostConfig | None = None) -> dict:
    """Ghost position and ETC surface for one defender at one sampled frame."""
    cfg = cfg or GhostConfig()
    sub = rows[rows.sample_id == sample_id]
    cfg1 = GhostConfig(**{**cfg.__dict__, "target_lead_s": float(sub.lead_s.iloc[0])})
    res = pvl(match, sub, model, pcol, cfg1, keep_grid=True)
    hit = res[res.defender_id == defender_id]
    if hit.empty:
        raise KeyError(f"defender {defender_id} not evaluated at sample {sample_id}")
    grid = next(gr for gr in res.attrs["grids"] if gr[1] == defender_id)
    return hit.iloc[0].to_dict() | {"points": grid[2], "etc": grid[3], "reachable_perc": grid[4]}
