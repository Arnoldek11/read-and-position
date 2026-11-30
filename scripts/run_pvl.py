"""Layer 2 + 3: expected threat conceded and Positioning Value Lost.

    python scripts/run_pvl.py [--matches ...] [--sensitivity] [--max-poss N]

Main run (all matches): Layer 1 tracking-only LOMO probabilities, defender orientation from
direction of travel (the version that scales). Pose run (two pose matches): pose-model
probabilities and pose orientation, compared with the velocity fallback on the same frames.
--sensitivity: one-at-a-time sweep of horizon, peripheral angle and unseen delay (pose matches).
Outputs in reports/: pvl_*.parquet, pvl_defenders.csv, pvl_teams_phase.csv, pvl_summary.json,
pvl_sensitivity.csv.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from readpos import pose as po
from readpos.io import POSE_MATCHES, available_matches, load_match
from readpos.optimise import GhostConfig, pvl
from readpos.paths import reports_dir
from readpos.predict import feature_table
from readpos.threat import fit_threat_model


def rows_with_probs(mid: int, src: pd.DataFrame, col: str) -> pd.DataFrame:
    T = feature_table([mid])
    p = src[src.match_id == mid][["sample_id", "cand_id", col]]
    return T.merge(p, on=["sample_id", "cand_id"])


def subsample(rows: pd.DataFrame, max_poss: int | None, seed: int = 0) -> pd.DataFrame:
    if not max_poss:
        return rows
    poss = rows.possession_id.unique()
    keep = np.random.default_rng(seed).choice(poss, min(max_poss, len(poss)), replace=False)
    return rows[rows.possession_id.isin(keep)]


def minutes_played(players: pd.DataFrame) -> pd.Series:
    """Tracked minutes (frames with player data, i.e. roughly ball-in-play time)."""
    return players.groupby("player_id").size() / 10 / 60


def phase_of(frames: pd.Series, phases: pd.DataFrame) -> pd.Series:
    ph = phases.sort_values("frame_start")
    i = np.searchsorted(ph.frame_start.to_numpy(), frames.to_numpy(), side="right") - 1
    ok = (i >= 0) & (frames.to_numpy() <= ph.frame_end.to_numpy()[np.maximum(i, 0)])
    lab = ph.team_out_of_possession_phase_type.to_numpy()[np.maximum(i, 0)]
    return pd.Series(np.where(ok, lab, "none"), index=frames.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", type=int)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--max-poss", type=int, default=None, help="possessions per match (speed)")
    a = ap.parse_args()
    mids = a.matches or available_matches()
    rep = reports_dir()
    t0 = time.time()
    model = fit_threat_model(available_matches())
    lomo = pd.read_parquet(rep / "predict_lomo.parquet")
    pose_lomo = pd.read_parquet(rep / "pose_lomo.parquet")

    # ---- main run: tracking-only probabilities, velocity orientation
    cfg = GhostConfig(orientation="velocity")
    parts, meta_rows = [], []
    for mid in mids:
        t = time.time()
        m = load_match(mid, pose=False)
        R = pvl(m, subsample(rows_with_probs(mid, lomo, "p_tracking"), a.max_poss), model,
                "p_tracking", cfg)
        R["phase"] = phase_of(R.frame, m.phases).to_numpy()
        R["team_id"] = R.defender_id.map(m.meta.players.set_index("player_id").team_id)
        parts.append(R)
        mins = minutes_played(m.players).rename("minutes").reset_index()
        mins["match_id"] = mid
        meta_rows.append(mins.merge(m.meta.players[["player_id", "short_name", "team_id",
                                                     "role"]], on="player_id"))
        print(f"{mid}: {len(R)} defender-frames, {R.sample_id.nunique()} frames "
              f"({time.time() - t:.0f} s)", flush=True)
    R = pd.concat(parts, ignore_index=True)
    R.to_parquet(rep / "pvl_tracking.parquet")
    players = pd.concat(meta_rows)

    # per defender
    mins = players.groupby("player_id").agg(minutes=("minutes", "sum"),
                                            name=("short_name", "first"),
                                            team_id=("team_id", "first"), role=("role", "first"))
    d = R.groupby("defender_id").agg(pvl=("pvl", "sum"), unseen=("pvl_unseen", "sum"),
                                     n=("pvl", "size"), matches=("match_id", "nunique"))
    d = d.join(mins, how="left")
    d["pvl_per90"] = d.pvl / d.minutes * 90
    d["unseen_share"] = d.unseen / d.pvl.where(d.pvl > 0)
    worst = (R.sort_values("pvl", ascending=False).groupby("defender_id").head(5)
             .groupby("defender_id").apply(lambda g: ";".join(
                 f"{r.match_id}:{r.frame}" for r in g.itertuples()), include_groups=False))
    d["worst5"] = worst
    d = d[d.minutes >= 60].sort_values("pvl_per90", ascending=False)  # tracked (in-play) min
    d.to_csv(rep / "pvl_defenders.csv")

    # per team x phase (team out of possession), zone
    R["zone"] = pd.cut(R.actual_x, [-60, -17.5, 17.5, 60], labels=["att_third", "middle",
                                                                    "def_third"])
    tp = R.groupby(["team_id", "phase"]).agg(pvl_mean=("pvl", "mean"), n=("pvl", "size"))
    tp.to_csv(rep / "pvl_teams_phase.csv")
    summary = {
        "defender_frames": len(R), "frames": int(R.groupby(["match_id", "sample_id"]).ngroups),
        "etc_mean": float(R.drop_duplicates(["match_id", "sample_id"]).etc_actual.mean()),
        "pvl_mean": float(R.pvl.mean()), "pvl_p90": float(R.pvl.quantile(0.9)),
        "share_zero_pvl": float((R.pvl < 1e-9).mean()),
        "unseen_frames_share": float(R.unseen.mean()),
        "unseen_pvl_share": float(R.pvl_unseen.sum() / R.pvl.sum()),
        "pvl_by_zone": R.groupby("zone", observed=True).pvl.mean().round(6).to_dict(),
    }
    print(json.dumps(summary, indent=1))
    print(d.head(10)[["name", "minutes", "pvl_per90", "unseen_share", "n"]].round(4))

    # ---- pose run on the pose matches: pose probabilities + pose orientation
    pose_parts = []
    for mid in [m for m in POSE_MATCHES if m in mids]:
        m = load_match(mid, pose=True)
        rows = subsample(rows_with_probs(mid, pose_lomo, "p_pose"), a.max_poss)
        Rp = pvl(m, rows, model, "p_pose", GhostConfig(orientation="auto"))
        Rv = pvl(m, rows, model, "p_pose", GhostConfig(orientation="velocity"))
        j = Rp.merge(Rv, on=["sample_id", "defender_id"], suffixes=("", "_vel"))
        pose_parts.append(j)
    if pose_parts:
        J = pd.concat(pose_parts, ignore_index=True)
        J.to_parquet(rep / "pvl_pose.parquet")
        both = J[J.orient_src.str.startswith("pose") & (J.orient_src_vel == "velocity")]
        summary["pose"] = {
            "defender_frames": len(J),
            "orient_src": J.orient_src.value_counts().to_dict(),
            "unseen_share_pose": float(J.unseen.mean()),
            "unseen_share_velocity": float(J.unseen_vel.mean()),
            "unseen_agreement_where_both": float((both.unseen == both.unseen_vel).mean()),
            "unseen_pvl_share_pose": float(J.pvl_unseen.sum() / J.pvl.sum()),
            "unseen_pvl_share_velocity": float(J.pvl_unseen_vel.sum() / J.pvl_vel.sum()),
            "pvl_mean_pose_probs": float(J.pvl.mean()),
        }
        print(json.dumps(summary["pose"], indent=1))
        # orientation error of the velocity fallback vs pose head yaw (all defender-frames)
        errs = []
        for mid in [m for m in POSE_MATCHES if m in mids]:
            m = load_match(mid, pose=True)
            pz = m.pose[m.pose.sync_ok].merge(m.players[["frame", "player_id", "vx", "vy"]],
                                              on=["frame", "player_id"])
            f = po.facing(pz)
            vy = po.velocity_yaw(pz.vx, pz.vy)
            errs.append(np.degrees(np.abs(po.wrap(vy - f.head_yaw.to_numpy()))))
        e = np.concatenate(errs)
        e = e[np.isfinite(e)]
        summary["velocity_vs_head_yaw_deg"] = {"median": float(np.median(e)),
                                               "p75": float(np.quantile(e, 0.75)),
                                               "share_gt_90": float(np.mean(e > 90)),
                                               "n": int(len(e))}
        print("velocity vs head yaw:", summary["velocity_vs_head_yaw_deg"])

    # ---- sensitivity (pose matches, pose orientation)
    if a.sensitivity:
        base = GhostConfig(orientation="auto")
        grid = [("base", base)]
        grid += [(f"h={h}", replace(base, horizon_s=h)) for h in (0.5, 1.5)]
        grid += [(f"periph={a_}", replace(base, fov=po.FOV(60, a_))) for a_ in (80, 120)]
        grid += [(f"delay={dl}", replace(base, reach=replace(base.reach, unseen_delay_s=dl)))
                 for dl in (0.2, 0.5)]
        rows_s = []
        for name, c in grid:
            for mid in POSE_MATCHES:
                m = load_match(mid, pose=True)
                rows = subsample(rows_with_probs(mid, pose_lomo, "p_pose"), a.max_poss or 300)
                Rs = pvl(m, rows, model, "p_pose", c)
                rows_s.append({"variant": name, "match_id": mid, "pvl_mean": Rs.pvl.mean(),
                               "unseen_share": Rs.unseen.mean(),
                               "unseen_pvl_share": Rs.pvl_unseen.sum() / Rs.pvl.sum(),
                               "n": len(Rs)})
            print(name, "done", flush=True)
        S = pd.DataFrame(rows_s)
        S.to_csv(rep / "pvl_sensitivity.csv", index=False)
        print(S.groupby("variant")[["pvl_mean", "unseen_share", "unseen_pvl_share"]].mean()
              .round(5).to_string())

    (rep / "pvl_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
