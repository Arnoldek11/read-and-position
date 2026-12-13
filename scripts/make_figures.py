"""Figures: README (fig1_hero, fig2_results) and a gallery (docs/gallery.md).

    python scripts/make_figures.py [--out final|quick] [--b MATCH:SAMPLE:DEFENDER]

README
  fig1_hero.png     A: a defender who did not see the ball 1 s earlier (PVL all unseen);
                    B: a defender who saw it and was still misplaced. Pose-model probabilities,
                    fields of view from pose head yaw.
  fig2_results.png  A: next-action accuracy vs time before release (run_pose.py);
                    B: recoverable share per team (run_teams.py, full mode).
Gallery (full-mode outputs): centre-back and full-back scatter (expected vs saved PVL),
ghost moves by line, where PVL is lost by situation, what gives the pass away (pose features),
phases, perception (pose vs velocity), lines per team.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from readpos.features import carrier_orientation
from readpos.io import ROLE_LINE, available_matches, load_match
from readpos.optimise import GhostConfig, _orientation, _state, optimal_position
from readpos.paths import reports_dir
from readpos.predict import feature_table
from readpos.threat import fit_threat_model
from readpos.view3d import relative_angle
from readpos.viz import (
    HERO_PANEL_ASPECT,
    fit_window,
    plot_bars,
    plot_defender_scatter,
    plot_hero,
    plot_perception,
    plot_pitch_grid,
    plot_results,
    plot_team_lines,
)

HERO_A = (1925299, 55, 51043)  # largest unseen-only PVL in the pose run
HERO_B = (1996435, 2306, 26766)  # seen, misplaced: Vriends before the Sydney FC goal
MIN_MINUTES = 120  # tracked (ball-in-play) minutes for the player scatters
PHASES = {"defending_direct": "Vs direct play", "defending_transition": "Transition",
          "low_block": "Low block", "defending_set_play": "Set play",
          "defending_quick_break": "Quick break", "chaotic": "Chaotic",
          "medium_block": "Medium block", "high_block": "High block"}
POSE_NAMES = {"head_off": "Head direction", "torso_off": "Torso direction",
              "lean_toward": "Lean towards target", "ankle_toward": "Feet towards target",
              "torso_turn": "Torso turning", "hip_off": "Hip direction",
              "head_turn": "Head turning", "hip_turn": "Hip turning",
              "head_torso_diff": "Head vs torso", "foot_off_min": "Foot direction",
              "head_angvel": "Head speed", "torso_angvel": "Torso speed",
              "lean_mag": "Lean amount", "pose_ok": "Pose available"}


# --------------------------------------------------------------------------- hero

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
    window = fit_window(xs, ys, m.meta.pitch_length, m.meta.pitch_width,
                        aspect=HERO_PANEL_ASPECT, min_w=46.0)
    move = float(np.hypot(info["ghost_x"] - info["actual_x"], info["ghost_y"] - info["actual_y"]))
    h = {**info, "yaw": float(yaw[0]), "number": float(num.get(did, np.nan))}
    frame = dict(snap=snap[["x", "y", "is_att", "player_id", "number"]], cands=cands,
                 carrier_xy=(cx, cy), highlights=[h], length=m.meta.pitch_length,
                 width=m.meta.pitch_width, carrier_yaw=c_yaw, fov_deg=cfg.fov.peripheral_deg,
                 window=window, ball0=tuple(ball0))
    # the 3D view: everyone 1 s earlier, when the model checks what the defender could see
    prev["number"] = prev.player_id.map(num).astype(float)
    top_c = big.sort_values("p").iloc[-1]
    att = snap[snap.is_att]
    tid = int(att.player_id.iloc[np.argmin(np.hypot(att.x - top_c.x, att.y - top_c.y))])
    me0, tg0 = (prev[prev.player_id == i].iloc[0] for i in (did, tid))
    view = dict(players=prev[["x", "y", "is_att", "player_id", "number"]], defender_id=did,
                yaw=float(yaw[0]), ball_xy=tuple(ball0), length=m.meta.pitch_length,
                width=m.meta.pitch_width, fov_deg=cfg.fov.peripheral_deg)
    target = dict(player_id=tid, number=float(num.get(tid, np.nan)), p=float(top_c.p),
                  dist_m=float(np.hypot(tg0.x - me0.x, tg0.y - me0.y)),
                  angle=relative_angle(float(yaw[0]), me0.x, me0.y, tg0.x, tg0.y),
                  ball_angle=relative_angle(float(yaw[0]), me0.x, me0.y, *ball0))
    stats = {"match_id": mid, "sample_id": sid, "frame": f, "defender_id": did,
             "orient_src": str(src[0]), "move_m": move, "lead_s": float(sub.lead_s.iloc[0]),
             **{k: float(info[k]) for k in ("etc_actual", "pvl", "pvl_unseen")},
             "unseen": bool(info["unseen"])}
    return {"frame": frame, "stats": stats, "view": view, "target": target}


def hero(path, b=HERO_B) -> list[dict]:
    rep = reports_dir()
    model = fit_threat_model(available_matches())
    pa, pb = panel(*HERO_A, model, rep), panel(*b, model, rep)
    titles = (("A", "Never saw the ball"), ("B", "Saw the ball, lost the runner"))
    for p, (tag, what) in zip((pa, pb), titles, strict=True):
        s = p["stats"]
        p["title"] = f"{tag} · {what}"
        t = p["target"]
        seen = abs(t["angle"]) <= p["view"]["fov_deg"]
        ball_txt = ("in view" if abs(t["ball_angle"]) <= p["view"]["fov_deg"]
                    else "in the blind spot")
        p["view_title"] = f"{tag} · 1 s earlier, in 3D, looking towards the ball"
        p["view_rings"] = {"ball": "#111111", t["player_id"]: "#111111"}
        p["view_caption"] = (f"Rings: the ball, {ball_txt}, and #{t['number']:.0f},"
                             f" the {t['p']:.0%} pass target, {t['dist_m']:.1f} m away, "
                             + ("in view." if seen else "in the blind spot."))
        why = ("Ball outside their field of view 1 s earlier: better spot out of reach"
               if s["unseen"] else "Ball in view: the better spot was reachable in time")
        when = "at the pass" if s["lead_s"] < 0.05 else f"{s['lead_s']:.1f} s before the pass"
        p["caption"] = (f"{when.capitalize()}: threat conceded {s['etc_actual'] * 1000:.1f} mxG"
                        f" · a {s['move_m']:.1f} m move cuts {s['pvl'] * 1000:.1f} mxG\n{why}")
    plot_hero(path, "Two Ways", "to Lose Value Without the Ball",
              ("A-League 2024/25", "Pose matches"), [pa, pb],
              note="% = probability that the ball goes to that teammate next (pose model). "
                   "mxG = thousandths of an expected goal: 10 mxG = 0.01 xG, i.e. a 1% chance "
                   "of a goal.")
    return [pa["stats"], pb["stats"]]


# --------------------------------------------------------------------------- gallery data

def location_cells(R: pd.DataFrame) -> list[pd.Series]:
    return [pd.cut(R.actual_x, np.arange(-55, 56, 5)),
            pd.cut(R.actual_y.abs(), [0, 6, 12, 20, 40]),
            pd.cut(R.etc_actual, [-1, 0.003, 0.01, 0.03, 1])]


def defender_table(R: pd.DataFrame, rep) -> pd.DataFrame:
    """Per defender: expected PVL P90 (situations faced) and value saved vs expected P90."""
    roles = pd.read_csv(rep / "pvl_defenders.csv").set_index("defender_id").role
    line = R.defender_id.map(roles).map(ROLE_LINE).fillna("midfield")
    R = R.assign(exp=R.groupby([*location_cells(R), line], observed=True).pvl.transform("mean"))
    g = R.groupby("defender_id").agg(pvl=("pvl", "sum"), exp=("exp", "sum"))
    meta = pd.read_csv(rep / "pvl_defenders.csv").set_index("defender_id")
    g = g.join(meta[["name", "minutes", "role", "team_id", "matches"]], how="inner")
    g = g[g.minutes >= MIN_MINUTES]
    g["x"] = g.exp / g.minutes * 90 * 1000
    g["y"] = (g.exp - g.pvl) / g.minutes * 90 * 1000
    g["line"] = g.role.map(ROLE_LINE).fillna("midfield")
    return g


def ghost_arrows(R: pd.DataFrame, min_n: int = 60) -> pd.DataFrame:
    """Mean ghost displacement (PVL-weighted) per 7.5 x 8.5 m cell of the defended half."""
    M = R[(R.pvl > 1e-6) & (R.actual_x > -5)].copy()
    M["dx"], M["dy"] = M.ghost_x - M.actual_x, M.ghost_y - M.actual_y
    M["cx"] = pd.cut(M.actual_x, np.arange(-7.5, 60, 7.5))
    M["cy"] = pd.cut(M.actual_y, np.arange(-34, 35, 8.5))
    rows = []
    for (_, _), g in M.groupby(["cx", "cy"], observed=True):
        if len(g) < min_n:
            continue
        w = g.pvl.to_numpy()
        rows.append({"x": g.actual_x.mean(), "y": g.actual_y.mean(),
                     "dx": np.average(g.dx, weights=w), "dy": np.average(g.dy, weights=w)})
    return pd.DataFrame(rows)


def gallery(rep, gal) -> None:
    R = pd.read_parquet(rep / "pvl_tracking.parquet")
    teams = pd.read_csv(rep / "teams.csv")
    names = dict(zip(teams.team_id, teams.team, strict=True))

    d = defender_table(R, rep)
    for line, bold, reg, k in (("centre-back", "The Well-Placed", "Centre-Back", 6),
                               ("full-back", "The Well-Placed", "Full-Back", 5)):
        s = d[d.line == line].copy()
        s["sub"] = [f"{names.get(t, '')} · {int(m)} m" for t, m in zip(s.team_id, s.matches,
                                                                        strict=True)]
        plot_defender_scatter(
            gal / f"players_{line.replace('-', '_')}.png", s, bold, reg,
            ("A-League 2024/25", "20 matches", f"{line}s*"),
            f"*Minimum {MIN_MINUTES} tracked minutes; m = matches. Expected = average PVL of the "
            "same line, location and threat level. Split-half reliability 0.38: indicative.",
            n_label=k)

    R["line"] = R.defender_id.map(d.line).fillna(
        R.defender_id.map(pd.read_csv(rep / "pvl_defenders.csv").set_index("defender_id")
                          .role).map(ROLE_LINE).fillna("midfield"))
    panels = [{"title": t, "arrows": ghost_arrows(R[R.line == ln]), "scale": 4.0}
              for ln, t in (("centre-back", "Centre-backs"), ("full-back", "Full-backs"),
                            ("midfield", "Midfielders"))]
    plot_pitch_grid(gal / "ghost_moves.png", panels, "Where Should", "They Have Been?",
                    ("A-League 2024/25", "20 matches", "Goal defended at the top"),
                    "Arrow: average move to the ghost position (x4), weighted by value lost; "
                    "dot: average position in the zone.")

    situations = (("Organised block", R.phase.isin(["low_block", "medium_block",
                                                    "high_block"])),
                  ("Transition & quick break", R.phase.isin(["defending_transition",
                                                             "defending_quick_break"])),
                  ("Set play", R.phase == "defending_set_play"))
    vmax = 1.2
    panels = [{"title": t, "heat": (R[m].actual_x, R[m].actual_y, R[m].pvl * 1000, (16, 8)),
               "vmax": vmax} for t, m in situations]
    plot_pitch_grid(gal / "where_lost.png", panels, "Where Value", "Is Lost, by Situation",
                    ("A-League 2024/25", "20 matches", "Mean PVL by defender location"),
                    f"Darker green = more value lost per defender-frame (scale 0–{vmax} mxG).")

    imp = pd.read_csv(rep / "pose_importance.csv", index_col=0).gain_share
    imp = imp[imp.index.isin(POSE_NAMES)].rename(index=POSE_NAMES).nlargest(8) * 100
    plot_bars(gal / "pose_signals.png", imp, "What Gives", "the Pass Away?",
              ("2 pose matches", "Ball carrier", "Stage-2 model"),
              ("Share of the Pose Model's Gain", "%"),
              note="Gain share in the stacked pose model (rest: tracking features).",
              n_green=1)

    v = json.loads((rep / "teams_validation.json").read_text())
    n = R.drop_duplicates(["match_id", "sample_id"]).phase.value_counts().to_dict()
    ph = pd.Series({f"{PHASES[k]}  (n={n.get(k, 0):,})": x * 100
                    for k, x in v["recoverable_share_by_phase"].items() if k in PHASES})
    plot_bars(gal / "phases.png", ph, "Positioning Costs Most", "Against Direct Play",
              ("A-League 2024/25", "20 matches", "Defending team's phase"),
              ("Recoverable Threat", "% of threat faced"), avg=v["recoverable_share"] * 100,
              avg_label=f"All phases {v['recoverable_share']:.1%}",
              note="n = frames. 'Vs direct play' rests on few frames.", n_green=2)

    s = json.loads((rep / "pvl_summary.json").read_text())
    ps = s["pose"]
    plot_perception(gal / "perception.png",
                    (ps["unseen_share_velocity"], ps["unseen_pvl_share_velocity"]),
                    (ps["unseen_share_pose"], ps["unseen_pvl_share_pose"]),
                    s["velocity_vs_head_yaw_deg"]["median"],
                    s["velocity_vs_head_yaw_deg"]["share_gt_90"])
    plot_team_lines(gal / "team_lines.png", pd.read_csv(rep / "teams_line.csv"))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--b", default=None, help="MATCH:SAMPLE:DEFENDER for panel B")
    ap.add_argument("--out", default="final", help="sub-folder of reports/ (quick mode: quick)")
    ap.add_argument("--only", default=None, choices=["readme", "gallery"])
    a = ap.parse_args()
    rep = reports_dir()
    out = rep / a.out
    out.mkdir(parents=True, exist_ok=True)
    teams, league = None, None
    if (rep / "teams.csv").exists():
        teams = pd.read_csv(rep / "teams.csv")
        league = json.loads((rep / "teams_validation.json").read_text())["recoverable_share"]
    if a.only != "gallery":
        mt = pd.read_csv(rep / "pose_metrics_all.csv")
        plot_results(mt, teams, out / "fig2_results.png", league)
        print(hero(out / "fig1_hero.png", tuple(map(int, a.b.split(":"))) if a.b else HERO_B))
    if a.only == "readme":
        return
    if teams is None:
        print("gallery skipped (needs full-mode outputs)")
        return
    gal = out / "gallery"
    gal.mkdir(exist_ok=True)
    gallery(rep, gal)


if __name__ == "__main__":
    main()
