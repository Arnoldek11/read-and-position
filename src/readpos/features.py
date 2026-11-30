"""(frame, candidate) feature table for the next-action model (Layer 1).

Unit: frame t sampled every `every_k` frames over the last `max_lead_s` of a `player_possession`
that ends in a pass (to a known target) or a shot. Candidates at t (DECISIONS D-005):
  * every teammate of the carrier on the pitch at t,
  * `shot`, if the carrier is within `shot_range_m` of goal at t.
Label: the executed candidate (intended pass target, or shot).

Coordinates are normalised so the team in possession attacks +x (goal at x = L/2, y = 0).

Leakage rule (tested in tests/test_features.py): features at t use only frames <= t.
Positions are at t; velocities are backward differences (`frames.causal_velocity`).
`elapsed_s` (time since the possession started) is allowed; time *remaining* is not.
`lead_s` (time to release) is kept for evaluation only and is never a feature.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from readpos.frames import TRACKING_FPS, causal_velocity
from readpos.io import passing_options, possessions

GOAL_HALF_WIDTH = 3.66
TEAMMATE_FEATURES = [
    "x", "y", "dx", "dy", "dist", "angle", "abs_angle", "speed", "v_fwd", "v_radial",
    "goal_dist", "goal_angle", "opp_nearest", "opp_within_3", "lane_min", "lane_n_2",
    "offside_margin", "dist_rank",
]
CARRIER_FEATURES = ["c_x", "c_y", "c_goal_dist", "c_goal_angle", "c_speed", "c_press",
                    "c_opp_within_5", "elapsed_s", "n_candidates"]
SHOT_FEATURES = ["shot_block_n"]
FEATURES = ["is_shot", *TEAMMATE_FEATURES, *CARRIER_FEATURES, *SHOT_FEATURES]
GI_FEATURES = ["gi_live", "sc_xthreat", "sc_xpass"]  # SkillCorner variant only


@dataclass(frozen=True)
class SampleConfig:
    every_k: int = 2
    max_lead_s: float = 2.0
    shot_range_m: float = 35.0
    open_play_only: bool = True


def decision_samples(pos: pd.DataFrame, cfg: SampleConfig = SampleConfig()) -> pd.DataFrame:
    """One row per sampled frame: sample_id, possession_id, frame, lead_s, carrier, label."""
    p = pos[(pos.end_type == "shot") | ((pos.end_type == "pass") & pos.target_id.notna())]
    if cfg.open_play_only:
        p = p[p.is_open_play]
    max_lead = int(round(cfg.max_lead_s * TRACKING_FPS))
    rows = []
    for d in p.itertuples():
        lo = max(int(d.frame_start), int(d.frame_end) - max_lead)
        for t in range(int(d.frame_end), lo - 1, -cfg.every_k):
            rows.append((d.event_id, t, int(d.period), int(d.team_id), int(d.player_id),
                         int(d.frame_start), int(d.frame_end), d.end_type,
                         -1 if d.end_type == "shot" else int(d.target_id)))
    s = pd.DataFrame(rows, columns=["possession_id", "frame", "period", "team_id", "carrier_id",
                                    "frame_start", "frame_end", "end_type", "target_id"])
    s["lead_s"] = (s.frame_end - s.frame) / TRACKING_FPS
    s["elapsed_s"] = (s.frame - s.frame_start) / TRACKING_FPS
    s.insert(0, "sample_id", np.arange(len(s)))
    return s


def _padded(df: pd.DataFrame, key: list[str], cols: list[str]) -> tuple[pd.MultiIndex, np.ndarray]:
    """Group rows by `key` into a NaN-padded array (n_groups, max_size, len(cols))."""
    df = df.sort_values(key)
    g = df.groupby(key, sort=True)
    gid = g.ngroup().to_numpy()
    slot = g.cumcount().to_numpy()
    out = np.full((gid.max() + 1, slot.max() + 1, len(cols)), np.nan)
    out[gid, slot] = df[cols].to_numpy(float)
    return pd.MultiIndex.from_frame(g.size().reset_index()[key]), out


def _lane(src: np.ndarray, dst: np.ndarray, opp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Min distance of opponents to the segment src->dst (only those between), and count < 2 m.

    src, dst: (R, 2); opp: (R, K, 2), NaN-padded.
    """
    seg = dst - src
    L2 = np.maximum(np.sum(seg**2, axis=1), 1e-9)[:, None]
    rel = opp - src[:, None]
    u = np.sum(rel * seg[:, None], axis=2) / L2
    proj = src[:, None] + np.clip(u, 0, 1)[..., None] * seg[:, None]
    d = np.linalg.norm(opp - proj, axis=2)
    between = (u > 0) & (u < 1)
    dm = np.where(between & ~np.isnan(d), d, np.inf)
    lane_min = np.min(dm, axis=1)
    return np.where(np.isinf(lane_min), 30.0, lane_min), np.sum(dm < 2.0, axis=1)


def _in_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Points p (R, K, 2) inside triangle (a, b, c), each (R, 2). NaN points -> False."""
    def cross(o, q, r):
        return ((q[..., 0] - o[..., 0]) * (r[..., 1] - o[..., 1])
                - (q[..., 1] - o[..., 1]) * (r[..., 0] - o[..., 0]))
    a, b, c = a[:, None], b[:, None], c[:, None]
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos) & ~np.isnan(p[..., 0])


def candidate_rows(samples: pd.DataFrame, players: pd.DataFrame, pitch_length: float,
                   cfg: SampleConfig = SampleConfig()) -> pd.DataFrame:
    """Feature rows for every (sample, candidate).

    `players` needs frame, player_id, team_id, x, y, attack_dir. Causal velocities are computed
    here from frames t-3..t only. Several samples may share a frame (not across teams).
    """
    need = set(samples.frame.tolist())
    hist = {f - k for f in need for k in range(4)}  # causal_velocity needs t-3..t contiguous
    pl = players.loc[players.frame.isin(hist),
                     ["frame", "player_id", "team_id", "x", "y", "attack_dir"]].copy()
    pl = causal_velocity(pl)
    pl = pl[pl.frame.isin(need)].rename(columns={"cvx": "vx", "cvy": "vy"})
    goal = np.array([pitch_length / 2, 0.0])

    # carrier rows; normalisation sign = the possessing team's attack direction
    car = samples.merge(pl[["frame", "player_id", "attack_dir"]],
                        left_on=["frame", "carrier_id"], right_on=["frame", "player_id"])
    car = car.drop(columns="player_id").rename(columns={"attack_dir": "sign"})
    car["_row"] = np.arange(len(car))

    # every player at the sampled frames, rotated into the possessing team's frame
    allp = pl.merge(car[["frame", "team_id", "sign"]].drop_duplicates(["frame", "team_id"])
                    .rename(columns={"team_id": "poss_team"}), on="frame")
    for c in ("x", "y", "vx", "vy"):
        allp[c] = allp[c] * allp.sign
    mine = allp[allp.team_id == allp.poss_team]
    theirs = allp[allp.team_id != allp.poss_team]

    cpos = car[["frame", "carrier_id", "_row"]].merge(
        mine[["frame", "player_id", "x", "y", "vx", "vy"]],
        left_on=["frame", "carrier_id"], right_on=["frame", "player_id"]).sort_values("_row")
    cxy = cpos[["x", "y"]].to_numpy()
    car["c_x"], car["c_y"] = cxy[:, 0], cxy[:, 1]
    car["c_speed"] = np.hypot(cpos.vx.to_numpy(), cpos.vy.to_numpy())

    oidx, oarr = _padded(theirs, ["frame", "poss_team"], ["x", "y"])
    oi = oidx.get_indexer(pd.MultiIndex.from_arrays([car.frame, car.team_id]))
    opp = np.where(oi[:, None, None] >= 0, oarr[np.maximum(oi, 0)], np.nan)  # (S, K, 2)
    od = np.linalg.norm(opp - cxy[:, None], axis=2)
    car["c_press"] = np.nanmin(np.where(np.isnan(od), np.inf, od), axis=1)
    car["c_opp_within_5"] = np.sum(od < 5, axis=1)
    gv = goal - cxy
    car["c_goal_dist"] = np.hypot(gv[:, 0], gv[:, 1])
    car["c_goal_angle"] = np.abs(np.arctan2(gv[:, 1], gv[:, 0]))
    ox = np.sort(np.nan_to_num(opp[..., 0], nan=-np.inf), axis=1)
    car["offside_line"] = np.maximum(ox[:, -2], 0.0)  # second-last defender, never own half

    # teammate candidates
    mates = car[["sample_id", "frame", "team_id", "carrier_id", "_row"]].merge(
        mine[["frame", "poss_team", "player_id", "x", "y", "vx", "vy"]],
        left_on=["frame", "team_id"], right_on=["frame", "poss_team"])
    mates = mates[mates.player_id != mates.carrier_id]
    r = mates._row.to_numpy()
    src, dst = cxy[r], mates[["x", "y"]].to_numpy()
    d = dst - src
    m = pd.DataFrame({"sample_id": mates.sample_id.to_numpy(),
                      "cand_id": mates.player_id.to_numpy(), "is_shot": 0,
                      "x": dst[:, 0], "y": dst[:, 1], "dx": d[:, 0], "dy": d[:, 1]})
    m["dist"] = np.hypot(d[:, 0], d[:, 1])
    m["angle"] = np.arctan2(d[:, 1], d[:, 0])
    m["abs_angle"] = np.abs(m.angle)
    v = mates[["vx", "vy"]].to_numpy()
    m["speed"] = np.hypot(v[:, 0], v[:, 1])
    m["v_fwd"] = v[:, 0]
    u = d / np.maximum(m.dist.to_numpy(), 1e-6)[:, None]
    m["v_radial"] = np.sum(v * u, axis=1)
    g = goal - dst
    m["goal_dist"] = np.hypot(g[:, 0], g[:, 1])
    m["goal_angle"] = np.abs(np.arctan2(g[:, 1], g[:, 0]))
    Om = opp[r]
    odm = np.linalg.norm(Om - dst[:, None], axis=2)
    m["opp_nearest"] = np.nanmin(np.where(np.isnan(odm), np.inf, odm), axis=1)
    m["opp_within_3"] = np.sum(odm < 3, axis=1)
    m["lane_min"], m["lane_n_2"] = _lane(src, dst, Om)
    m["offside_margin"] = dst[:, 0] - car.offside_line.to_numpy()[r]
    m["dist_rank"] = m.groupby("sample_id").dist.rank(method="first")

    # shot candidates
    sc = car[car.c_goal_dist <= cfg.shot_range_m]
    rs = sc._row.to_numpy()
    p1 = np.tile([goal[0], GOAL_HALF_WIDTH], (len(sc), 1))
    p2 = np.tile([goal[0], -GOAL_HALF_WIDTH], (len(sc), 1))
    shot = pd.DataFrame({"sample_id": sc.sample_id.to_numpy(), "cand_id": -1, "is_shot": 1,
                         "shot_block_n": _in_triangle(opp[rs], cxy[rs], p1, p2).sum(axis=1)})

    rows = pd.concat([m, shot], ignore_index=True)
    keep = ["sample_id", "possession_id", "frame", "period", "team_id", "lead_s", "carrier_id",
            "target_id", "end_type", "sign", "c_x", "c_y", "c_goal_dist", "c_goal_angle",
            "c_speed", "c_press", "c_opp_within_5", "elapsed_s"]
    rows = rows.merge(car[keep], on="sample_id")
    rows["n_candidates"] = rows.groupby("sample_id").sample_id.transform("size")
    rows["label"] = (rows.cand_id == rows.target_id).astype(int)
    for c in FEATURES:
        if c not in rows:
            rows[c] = np.nan
    # keep frames whose executed candidate is in the set (e.g. shot from > shot_range: dropped)
    ok = rows.groupby("sample_id").label.transform("sum") == 1
    return rows[ok].sort_values(["sample_id", "cand_id"]).reset_index(drop=True)


def add_gi_features(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """SkillCorner Game Intelligence option values (variant / baseline only, see data_notes)."""
    o = passing_options(events)[["possession_id", "option_player_id", "frame_start", "frame_end",
                                 "sc_xthreat", "sc_xpass"]]
    j = rows[["sample_id", "possession_id", "frame", "cand_id"]].merge(
        o, left_on=["possession_id", "cand_id"], right_on=["possession_id", "option_player_id"])
    j["gi_live"] = ((j.frame >= j.frame_start) & (j.frame <= j.frame_end)).astype(int)
    j = j.sort_values("gi_live").drop_duplicates(["sample_id", "cand_id"], keep="last")
    out = rows.merge(j[["sample_id", "cand_id", "gi_live", "sc_xthreat", "sc_xpass"]],
                     on=["sample_id", "cand_id"], how="left")
    out["gi_live"] = out.gi_live.fillna(0).astype(int)
    return out


def build_feature_table(match, cfg: SampleConfig = SampleConfig(),
                        with_gi: bool = True) -> pd.DataFrame:
    """Feature table for one `readpos.io.Match`."""
    samples = decision_samples(possessions(match.events), cfg)
    rows = candidate_rows(samples, match.players, match.meta.pitch_length, cfg)
    if with_gi:
        rows = add_gi_features(rows, match.events)
    rows.insert(0, "match_id", match.match_id)
    return rows


# ---------------------------------------------------------------------------------------------
# Pose features (pose matches only). All from the carrier's pose at t and t - lag (causal).

POSE_FEATURES = [
    "pose_ok", "head_off", "torso_off", "hip_off", "head_torso_diff",
    "head_turn", "torso_turn", "hip_turn", "head_angvel", "torso_angvel",
    "lean_toward", "lean_mag", "foot_off_min", "ankle_toward",
]


def carrier_orientation(pose: pd.DataFrame, max_err_cm: float = 15.0) -> pd.DataFrame:
    """Per (frame, player_id): head/torso/hip/foot yaw and trunk-lean vector (pitch frame).

    `pose` is the 10 fps aligned table (io.align_pose_to_tracking); rows with sync_ok False
    are dropped. Foot yaw = heel -> big toe, per foot.
    """
    from readpos import pose as po

    p = pose[pose.sync_ok].reset_index(drop=True)
    f = po.facing(p, max_err_cm)
    out = p[["frame", "player_id"]].copy()
    out[["head_yaw", "torso_yaw", "hip_yaw"]] = f[["head_yaw", "torso_yaw", "hip_yaw"]].to_numpy()
    for side in ("l", "r"):
        hx, hy = p[f"{side}Heel_x"], p[f"{side}Heel_y"]
        tx, ty = p[f"{side}BigToe_x"], p[f"{side}BigToe_y"]
        ok = (p[f"{side}Heel_err"] <= max_err_cm) & (p[f"{side}BigToe_err"] <= max_err_cm)
        out[f"{side}foot_yaw"] = np.where(ok, np.arctan2(ty - hy, tx - hx), np.nan)
    ok = (p.neck_err <= max_err_cm) & (p.midHip_err <= max_err_cm)
    out["lean_x"] = np.where(ok, p.neck_x - p.midHip_x, np.nan)
    out["lean_y"] = np.where(ok, p.neck_y - p.midHip_y, np.nan)
    ok = (p.lAnkle_err <= max_err_cm) & (p.rAnkle_err <= max_err_cm)
    out["ankle_x"] = np.where(ok, (p.lAnkle_x + p.rAnkle_x) / 2 - p.midHip_x, np.nan)
    out["ankle_y"] = np.where(ok, (p.lAnkle_y + p.rAnkle_y) / 2 - p.midHip_y, np.nan)
    return out


def add_pose_features(rows: pd.DataFrame, pose: pd.DataFrame, pitch_length: float,
                      lag_s: float = 0.5) -> pd.DataFrame:
    """Carrier pose features relative to each candidate. Needs rows from `candidate_rows`."""
    from readpos.pose import wrap

    ori = carrier_orientation(pose)
    lag = int(round(lag_s * TRACKING_FPS))
    yaw_cols = ["head_yaw", "torso_yaw", "hip_yaw", "lfoot_yaw", "rfoot_yaw"]
    vec_cols = ["lean_x", "lean_y", "ankle_x", "ankle_y"]
    now = rows[["frame", "carrier_id"]].merge(
        ori, left_on=["frame", "carrier_id"], right_on=["frame", "player_id"], how="left")
    past = rows[["frame", "carrier_id"]].assign(frame=rows.frame - lag).merge(
        ori, left_on=["frame", "carrier_id"], right_on=["frame", "player_id"], how="left")
    sign = rows.sign.to_numpy()
    rot = np.where(sign < 0, np.pi, 0.0)  # 180 deg rotation into the attacking frame
    Y = {c: wrap(now[c].to_numpy() + rot) for c in yaw_cols}
    Yp = {c: wrap(past[c].to_numpy() + rot) for c in yaw_cols[:3]}
    V = {c: now[c].to_numpy() * sign for c in vec_cols}

    # bearing carrier -> candidate (normalised frame); shot -> goal centre
    shot_b = np.arctan2(-rows.c_y.to_numpy(), pitch_length / 2 - rows.c_x.to_numpy())
    b = np.where(rows.is_shot.to_numpy() == 1, shot_b, rows.angle.to_numpy())
    ub = np.stack([np.cos(b), np.sin(b)], axis=1)

    out = rows.copy()
    out["pose_ok"] = (~np.isnan(Y["head_yaw"]) | ~np.isnan(Y["torso_yaw"])).astype(int)
    for k in ("head", "torso", "hip"):
        off = np.abs(wrap(b - Y[f"{k}_yaw"]))
        out[f"{k}_off"] = off
        out[f"{k}_turn"] = off - np.abs(wrap(b - Yp[f"{k}_yaw"]))  # < 0: turning toward it
    out["head_torso_diff"] = np.abs(wrap(Y["head_yaw"] - Y["torso_yaw"]))
    out["head_angvel"] = np.abs(wrap(Y["head_yaw"] - Yp["head_yaw"])) / lag_s
    out["torso_angvel"] = np.abs(wrap(Y["torso_yaw"] - Yp["torso_yaw"])) / lag_s
    lean = np.stack([V["lean_x"], V["lean_y"]], axis=1)
    out["lean_toward"] = np.sum(lean * ub, axis=1)
    out["lean_mag"] = np.hypot(lean[:, 0], lean[:, 1])
    out["foot_off_min"] = np.fmin(np.abs(wrap(b - Y["lfoot_yaw"])),
                                  np.abs(wrap(b - Y["rfoot_yaw"])))
    out["ankle_toward"] = V["ankle_x"] * ub[:, 0] + V["ankle_y"] * ub[:, 1]
    return out
