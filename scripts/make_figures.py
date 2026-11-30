"""README figures.

    python scripts/make_figures.py [--hero MATCH:SAMPLE:DEFENDER]

fig1_hero.png: one frame, Layer 1 (pass probabilities from the pose model), Layer 3 (ghost
defender) and the defender's field of view from pose head yaw at t - h.
fig2_lead_time.png: next-action top-1 accuracy vs time before release, tracking vs pose.
Default hero: the frame with the largest PVL that is unseen-only (pose orientation).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from readpos.features import carrier_orientation
from readpos.io import available_matches, load_match
from readpos.optimise import GhostConfig, _orientation, _state, optimal_position
from readpos.paths import reports_dir
from readpos.predict import feature_table
from readpos.threat import fit_threat_model
from readpos.viz import BLUE, ORANGE, plot_freeze_frame, plot_lead_curve


def pick_hero(rep) -> tuple[int, int, int]:
    J = pd.read_parquet(rep / "pvl_pose.parquet")
    J = J[J.orient_src.str.startswith("pose") & J.unseen]
    r = J.sort_values("pvl_unseen", ascending=False).iloc[0]
    return int(r.match_id), int(r.sample_id), int(r.defender_id)


def hero(mid: int, sid: int, did: int, path) -> dict:
    rep = reports_dir()
    model = fit_threat_model(available_matches())
    m = load_match(mid, pose=True)
    T = feature_table([mid])
    P = pd.read_parquet(rep / "pose_lomo.parquet")
    sub = T[T.sample_id == sid].merge(P[(P.match_id == mid) & (P.sample_id == sid)]
                                      [["sample_id", "cand_id", "p_pose"]],
                                      on=["sample_id", "cand_id"])
    cfg = GhostConfig(orientation="auto")
    info = optimal_position(m, sub, model, sid, did, "p_pose", cfg)
    f, team, sgn = int(sub.frame.iloc[0]), int(sub.team_id.iloc[0]), int(sub.sign.iloc[0])
    snap = _state(m.players, np.array([f]), np.array([team]))
    rot = np.pi if sgn < 0 else 0.0
    co = carrier_orientation(m.pose)
    c = co[(co.frame == f) & (co.player_id == sub.carrier_id.iloc[0])]
    c_yaw = float(c.head_yaw.iloc[0]) + rot if len(c) else None
    lag = int(round(cfg.horizon_s * 10))
    prev = _state(m.players, np.array([f - lag]), np.array([team]))
    v0 = prev[prev.player_id == did][["vx", "vy"]].to_numpy(float)
    d_yaw, src = _orientation(m, np.array([f - lag]), np.array([did]), np.array([sgn]), v0,
                              "auto")
    cands = sub.rename(columns={"p_pose": "p"})[["x", "y", "p", "is_shot"]]
    cx, cy = sub.c_x.iloc[0], sub.c_y.iloc[0]
    ax_, ay_ = info["actual_x"], info["actual_y"]
    big = cands[(cands.is_shot == 0) & (cands.p >= 0.03)]
    xs = np.r_[cx, ax_, big.x]
    ys = np.r_[cy, ay_, big.y]
    half = m.meta.pitch_length / 2
    window = (max(xs.min() - 6, -half - 2), half + 3,
              max(ys.min() - 6, -m.meta.pitch_width / 2 - 1),
              min(max(ys.max() + 14, 12), m.meta.pitch_width / 2 + 1))  # headroom: info box
    tag = "never saw the pass coming" if info["unseen"] else "saw it and was still misplaced"
    plot_freeze_frame(snap[["x", "y", "is_att", "player_id"]], cands, (cx, cy), info, path,
                      m.meta.pitch_length, m.meta.pitch_width, carrier_yaw=c_yaw,
                      defender_yaw=float(d_yaw[0]), fov_deg=cfg.fov.peripheral_deg,
                      window=window,
                      title=f"The ringed defender {tag}")
    return {"match_id": mid, "sample_id": sid, "defender_id": did, "frame": f,
            "orient_src": str(src[0]), "pvl": info["pvl"], "pvl_unseen": info["pvl_unseen"],
            "etc_actual": info["etc_actual"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", default=None, help="MATCH:SAMPLE:DEFENDER")
    a = ap.parse_args()
    rep = reports_dir()
    out = rep / "final"
    out.mkdir(parents=True, exist_ok=True)
    mt = pd.read_csv(rep / "pose_metrics_all.csv")
    plot_lead_curve(mt, {"base": ("tracking only", BLUE), "pose": ("tracking + body pose", ORANGE)},
                    out / "fig2_lead_time.png",
                    title="Predicting the next action: pose sees it coming earlier")
    mid, sid, did = (map(int, a.hero.split(":")) if a.hero else pick_hero(rep))
    print(hero(mid, sid, did, out / "fig1_hero.png"))


if __name__ == "__main__":
    main()
