"""Figures: README (fig1_hero, fig2_results) and a gallery for the docs.

    python scripts/make_figures.py

fig1_hero.png   one frame, two defenders, two kinds of loss: one did not see the ball 1 s
                earlier (PVL all unseen), one saw it and was still misplaced. Pass
                probabilities from the pose model; fields of view from pose head yaw.
fig2_results.png  A: next-action accuracy vs time before release, tracking vs pose (needs
                run_pose.py); B: recoverable share per team (needs run_teams.py, full mode).
gallery_*.png   perception (pose vs velocity), phases, lines per team (full mode outputs).
The hero frame is fixed (HERO) so the README stays stable: 1925299 frame 412 holds the largest
unseen-only PVL of the pose run and, in the same frame, a seen-but-misplaced defender.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from readpos.features import carrier_orientation
from readpos.io import available_matches, load_match
from readpos.optimise import GhostConfig, _orientation, _state, optimal_position
from readpos.paths import reports_dir
from readpos.predict import feature_table
from readpos.threat import fit_threat_model
from readpos.viz import (
    CREDIT,
    fit_window,
    plot_hero,
    plot_perception,
    plot_phase,
    plot_results,
    plot_team_lines,
)

HERO_A = (1925299, 55, 51043)  # largest unseen-only PVL in the pose run
HERO_B = (1996435, 847, 998256)  # seen, misplaced: large PVL, clear 4.6 m move


def panel(mid: int, sid: int, did: int, model, rep) -> dict:
    """Everything one hero panel needs, for defender `did` at sampled frame `sid`."""
    m = load_match(mid, pose=True)
    T = feature_table([mid])
    P = pd.read_parquet(rep / "pose_lomo.parquet")
    sub = T[T.sample_id == sid].merge(P[(P.match_id == mid) & (P.sample_id == sid)]
                                      [["sample_id", "cand_id", "p_pose"]],
                                      on=["sample_id", "cand_id"])
    cfg = GhostConfig(orientation="auto")
    f, team, sgn = int(sub.frame.iloc[0]), int(sub.team_id.iloc[0]), int(sub.sign.iloc[0])
    lag = int(round(cfg.horizon_s * 10))
    snap = _state(m.players, np.array([f]), np.array([team]))
    prev = _state(m.players, np.array([f - lag]), np.array([team]))
    num = m.meta.players.set_index("player_id").number
    snap["number"] = snap.player_id.map(num).astype(float)
    info = optimal_position(m, sub, model, sid, did, "p_pose", cfg)
    v0 = prev[prev.player_id == did][["vx", "vy"]].to_numpy(float)
    yaw, src = _orientation(m, np.array([f - lag]), np.array([did]), np.array([sgn]), v0, "auto")
    ball0 = m.ball.set_index("frame").loc[f - lag, ["ball_x", "ball_y"]].to_numpy(float) * sgn
    co = carrier_orientation(m.pose)
    c = co[(co.frame == f) & (co.player_id == sub.carrier_id.iloc[0])]
    c_yaw = float(c.head_yaw.iloc[0]) + (np.pi if sgn < 0 else 0.0) if len(c) else None
    cands = sub.rename(columns={"p_pose": "p"})[["x", "y", "p", "is_shot"]]
    cx, cy = float(sub.c_x.iloc[0]), float(sub.c_y.iloc[0])
    big = cands[(cands.is_shot == 0) & (cands.p >= 0.03)]
    xs = np.r_[cx, big.x, info["actual_x"], info["ghost_x"], ball0[0]]
    ys = np.r_[cy, big.y, info["actual_y"], info["ghost_y"], ball0[1]]
    window = fit_window(xs, ys, m.meta.pitch_length, m.meta.pitch_width, aspect=1.0)
    move = float(np.hypot(info["ghost_x"] - info["actual_x"], info["ghost_y"] - info["actual_y"]))
    h = {**info, "yaw": float(yaw[0]), "number": float(num.get(did, np.nan))}
    frame = dict(snap=snap[["x", "y", "is_att", "player_id", "number"]], cands=cands,
                 carrier_xy=(cx, cy), highlights=[h], length=m.meta.pitch_length,
                 width=m.meta.pitch_width, carrier_yaw=c_yaw, fov_deg=cfg.fov.peripheral_deg,
                 window=window)
    stats = {"match_id": mid, "sample_id": sid, "frame": f, "defender_id": did,
             "orient_src": str(src[0]), "move_m": move, "lead_s": float(sub.lead_s.iloc[0]),
             **{k: float(info[k]) for k in ("etc_actual", "pvl", "pvl_unseen")},
             "unseen": bool(info["unseen"])}
    return {"frame": frame, "ball0": tuple(ball0), "stats": stats}


def hero(path, b=HERO_B) -> list[dict]:
    rep = reports_dir()
    model = fit_threat_model(available_matches())
    pa, pb = panel(*HERO_A, model, rep), panel(*b, model, rep)
    titles = (("A", "Didn't see it coming"), ("B", "Saw it, still out of place"))
    for p, (tag, what) in zip((pa, pb), titles, strict=True):
        s = p["stats"]
        p["title"] = f"{tag} · {what}"
        why = ("Ball outside their field of view 1 s earlier: the better spot was out of reach"
               if s["unseen"] else "Ball in view: the better spot was reachable in time")
        p["caption"] = (f"Threat conceded {s['etc_actual'] * 1000:.1f} mxG. A {s['move_m']:.1f} m"
                        f" move (ghost) cuts it by {s['pvl'] * 1000:.1f} mxG.\n{why}.")
    plot_hero(path, "Two ways a defender loses value",
              "0.6 s before the pass · lines: where the ball goes next (pose model) · "
              "ghost: best spot reachable in 1 s  ·  " + CREDIT, [pa, pb])
    return [pa["stats"], pb["stats"]]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--b", default=None, help="MATCH:SAMPLE:DEFENDER for panel B")
    ap.add_argument("--out", default="final", help="sub-folder of reports/ (quick mode: quick)")
    a = ap.parse_args()
    rep = reports_dir()
    out = rep / a.out
    out.mkdir(parents=True, exist_ok=True)
    mt = pd.read_csv(rep / "pose_metrics_all.csv")
    teams, league = None, None
    if (rep / "teams.csv").exists():
        teams = pd.read_csv(rep / "teams.csv")
        league = json.loads((rep / "teams_validation.json").read_text())["recoverable_share"]
    plot_results(mt, teams, out / "fig2_results.png", league)
    print(hero(out / "fig1_hero.png", tuple(map(int, a.b.split(":"))) if a.b else HERO_B))

    if teams is None:
        print("gallery skipped (needs full-mode outputs)")
        return
    gal = out / "gallery"
    gal.mkdir(exist_ok=True)
    s = json.loads((rep / "pvl_summary.json").read_text())
    ps = s["pose"]
    plot_perception(gal / "perception.png",
                    (ps["unseen_share_velocity"], ps["unseen_pvl_share_velocity"]),
                    (ps["unseen_share_pose"], ps["unseen_pvl_share_pose"]),
                    s["velocity_vs_head_yaw_deg"]["median"],
                    s["velocity_vs_head_yaw_deg"]["share_gt_90"])
    v = json.loads((rep / "teams_validation.json").read_text())
    R = pd.read_parquet(rep / "pvl_tracking.parquet", columns=["match_id", "sample_id", "phase"])
    n = R.drop_duplicates(["match_id", "sample_id"]).phase.value_counts().to_dict()
    plot_phase(gal / "phases.png", v["recoverable_share_by_phase"], v["recoverable_share"], n)
    plot_team_lines(gal / "team_lines.png", pd.read_csv(rep / "teams_line.csv"))


if __name__ == "__main__":
    main()
