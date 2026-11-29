"""Reproduce the Read & Position results.

    python reproduce.py --mode quick   # one pose match (1925299), target < 10 min
    python reproduce.py --mode full    # all matches

Each stage is added as its milestone lands (docs/ROADMAP.md). Stages not yet implemented are
reported and skipped, never faked.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from readpos.io import POSE_MATCHES, available_matches, load_match
from readpos.paths import reports_dir

QUICK_MATCH = 1925299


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

    for stage in ("predict (M2-M3)", "threat (M4)", "PVL (M5)", "figures (M6)"):
        print(f"== {stage}: not implemented yet, skipped")


if __name__ == "__main__":
    main()
