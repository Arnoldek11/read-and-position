"""Reproduce the Read & Position results.

    python reproduce.py --mode quick   # one pose match (1925299), target < 10 min
    python reproduce.py --mode full    # all matches

Each stage is added as its milestone lands (docs/ROADMAP.md). Stages not yet implemented are
reported and skipped, never faked.
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from readpos.features import FEATURES
from readpos.io import POSE_MATCHES, available_matches, load_match
from readpos.optimise import GhostConfig, pvl
from readpos.paths import reports_dir
from readpos.predict import ModelConfig, baselines, feature_table, frame_metrics, lomo
from readpos.threat import fit_threat_model

QUICK_MATCH = 1925299
QUICK_POSS = 150  # possessions for the quick PVL run
HERO = "1925299:55:51043"  # README fig. 1 (largest unseen-only PVL in the full pose run)


def data_layer_checks(match_ids: list[int]) -> dict:
    """Sanity checks from the spec (section 7) that can run on the data layer alone."""
    out = {}
    for mid in match_ids:
        t0 = time.time()
        m = load_match(mid)
        pos = m.possessions()
        car = pos.merge(m.players[["frame", "player_id", "x", "y"]],
                        left_on=["frame_start", "player_id"], right_on=["frame", "player_id"])
        r = {
            "n_frames": int(m.ball.frame.nunique()),
            "n_possessions": len(pos),
            "n_passing_options": len(m.passing_options()),
            "event_vs_tracking_median_m": float(np.median(np.hypot(car.x - car.x_start,
                                                                   car.y - car.y_start))),
        }
        if m.has_pose:
            r["pose_vs_tracking_median_m"] = float(m.pose.sync_offset_m.median())
            r["pose_sync_ok_share"] = float(m.pose.sync_ok.mean())
        r["load_s"] = round(time.time() - t0, 1)
        out[str(mid)] = r
        print(mid, r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    a = ap.parse_args()
    matches = [QUICK_MATCH] if a.mode == "quick" else available_matches()
    rep = reports_dir()
    rep.mkdir(parents=True, exist_ok=True)

    print(f"== data layer ({a.mode}: {len(matches)} matches; pose: {POSE_MATCHES})")
    checks = data_layer_checks(matches)
    (rep / f"data_layer_{a.mode}.json").write_text(json.dumps(checks, indent=2))

    print("== predict: tracking-only next-action model")
    if a.mode == "quick":  # one fold: train on the other matches, test on QUICK_MATCH
        t0 = time.time()
        T = feature_table(available_matches())
        pred = T[["match_id", "sample_id", "cand_id", "label", "lead_s", "is_shot"]].copy()
        pred = pred.join(baselines(T))
        pred["p_tracking"] = lomo(T, ModelConfig(features=FEATURES), "tracking",
                                  matches=[QUICK_MATCH])
        pred = pred[pred.match_id == QUICK_MATCH]
        cols = ["p_uniform", "p_nearest", "p_sc_xthreat", "p_tracking"]
        summary = {c: {m: round(float(frame_metrics(pred, c)[m].mean()), 4)
                       for m in ("logloss", "top1", "brier")} for c in cols}
        (rep / "predict_quick.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=1), f"({time.time() - t0:.0f} s)")
    else:
        print("   run: python scripts/run_predict.py  (20-fold LOMO, slow)")

    print("== pose: lead-time gain on the two pose matches (scripts/run_pose.py)")
    runpy.run_path(str(Path(__file__).parent / "scripts" / "run_pose.py"), run_name="__main__")

    print("== threat: xG, pass completion and value grid (fit on all matches, cached)")
    t0 = time.time()
    model = fit_threat_model(available_matches())
    print(f"   xg_coef {np.round(model.xg_coef, 3)}  pass_coef {np.round(model.pass_coef, 3)}"
          f" ({time.time() - t0:.0f} s)")

    scripts = Path(__file__).parent / "scripts"
    if a.mode == "quick":
        print(f"== PVL: ghost defender on {QUICK_MATCH} ({QUICK_POSS} possessions, pose model)")
        t0 = time.time()
        rp = runpy.run_path(str(scripts / "run_pvl.py"))
        m = load_match(QUICK_MATCH, pose=True)
        P = pd.read_parquet(rep / "pose_lomo.parquet")
        rows = rp["subsample"](rp["rows_with_probs"](QUICK_MATCH, P, "p_pose"), QUICK_POSS)
        out = {}
        for orient in ("auto", "velocity"):
            R = pvl(m, rows, model, "p_pose", GhostConfig(orientation=orient))
            out[orient] = {"defender_frames": len(R), "pvl_mean": float(R.pvl.mean()),
                           "unseen_share": float(R.unseen.mean()),
                           "unseen_pvl_share": float(R.pvl_unseen.sum() / R.pvl.sum())}
        (rep / "pvl_quick.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=1), f"({time.time() - t0:.0f} s)")
    else:
        print("== PVL: all matches + pose comparison + sensitivity (slow, ~80 min)")
        sys.argv = ["run_pvl.py", "--sensitivity"]
        runpy.run_path(str(scripts / "run_pvl.py"), run_name="__main__")
        runpy.run_path(str(scripts / "pvl_stability.py"), run_name="__main__")
        runpy.run_path(str(scripts / "run_teams.py"), run_name="__main__")

    print("== figures: reports/final/fig1_hero.png, fig2_lead_time.png")
    sys.argv = ["make_figures.py"] + (["--hero", HERO] if a.mode == "quick" else [])
    runpy.run_path(str(scripts / "make_figures.py"), run_name="__main__")


if __name__ == "__main__":
    main()
