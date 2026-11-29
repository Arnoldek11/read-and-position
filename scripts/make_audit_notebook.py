"""Generate notebooks/00_schema_audit.ipynb (then run it with nbconvert --execute)."""

from __future__ import annotations

import json
from pathlib import Path

CELLS = [
    ("md", "# 00 · Schema audit\n\nEvery file's structure, frame rates, coordinate system and "
           "event counts, checked on the real data. Findings are summarised in "
           "`docs/data_notes.md`. Set `READPOS_DATA_DIR` before running."),
    ("code", """import zipfile, orjson, numpy as np, pandas as pd
from readpos.io import (available_matches, match_dir, load_meta, load_events, load_phases,
                        load_match, possessions, passing_options)
from readpos.paths import data_dir, pose_zip_path
pd.set_option("display.width", 160, "display.max_columns", 30)
MID = 1925299
MATCHES = available_matches()
print(data_dir(), len(MATCHES), "matches")"""),
    ("md", "## 1. Files per match"),
    ("code", """for p in sorted(match_dir(MID).iterdir()):
    print(f"{p.name:45s} {p.stat().st_size / 1e6:8.1f} MB")"""),
    ("md", "## 2. Match sheet"),
    ("code", """m = orjson.loads((match_dir(MID) / f"{MID}_match.json").read_bytes())
print(sorted(m.keys()))
meta = load_meta(MID)
print("pitch", meta.pitch_length, "x", meta.pitch_width, "| home side by period:", meta.home_side)
meta.periods"""),
    ("md", "## 3. Tracking (JSONL, 10 fps)"),
    ("code", """with open(match_dir(MID) / f"{MID}_tracking_extrapolated.jsonl", "rb") as fh:
    recs = [orjson.loads(next(fh)) for _ in range(400)]
r = next(r for r in recs if r["player_data"])
print("record keys:", sorted(r.keys()))
print("player keys:", sorted(r["player_data"][0].keys()))
print("ball:", r["ball_data"], "| possession:", r["possession"])
ts = pd.to_timedelta([x["timestamp"] for x in recs if x["timestamp"]])
print("median frame step:", np.median(np.diff(ts.total_seconds())), "s")"""),
    ("code", """mt = load_match(MID, pose=False)
P = mt.players
print(P.dtypes.to_string())
print("x range", P.x.min().round(1), P.x.max().round(1), "| y range", P.y.min().round(1), P.y.max().round(1))
print("detected share", P.is_detected.mean().round(3))
print("ball possession group", mt.ball.poss_group.value_counts(dropna=False).to_dict())"""),
    ("md", "## 4. Dynamic events"),
    ("code", """E = load_events(MID)
print(E.shape)
print(E.event_type.value_counts().to_string())
E.dtypes.value_counts()"""),
    ("code", """counts = pd.DataFrame({mid: load_events(mid).event_type.value_counts() for mid in MATCHES}).T
counts.describe().round(0)"""),
    ("md", "### Event coordinates are in the attacking frame\n"
           "Carrier tracking position at possession start vs event `x_start, y_start`, "
           "before and after rotating by `attacking_side`."),
    ("code", """pos = possessions(E)
j = pos.merge(P[["frame", "player_id", "x", "y"]], left_on=["frame_start", "player_id"],
              right_on=["frame", "player_id"])
raw = np.hypot(j.x - j.x_start_att, j.y - j.y_start_att)
rot = np.hypot(j.x - j.x_start, j.y - j.y_start)
print(f"median error raw {raw.median():.2f} m -> rotated {rot.median():.2f} m (n={len(j)})")"""),
    ("md", "### Passing options and their link to possessions"),
    ("code", """O = passing_options(E)
print("linked to a possession:", O.possession_id.isin(pos.event_id).mean())
print("options per possession:", O.groupby("possession_id").size().describe().round(2).to_dict())
pas = pos[pos.end_type == "pass"]
listed = O.groupby("possession_id").option_player_id.apply(set)
cov = np.mean([t in listed.get(e, set()) for e, t in zip(pas.event_id, pas.target_id)])
print(f"pass target listed as an option: {cov:.3f}")
ol = O.merge(pos[["event_id", "frame_start"]].rename(columns={"event_id": "possession_id", "frame_start": "pfs"}))
print("share of options whose window starts after the possession starts:",
      (ol.frame_start > ol.pfs).mean().round(3))"""),
    ("md", "## 5. Phases of play"),
    ("code", """ph = load_phases(MID)
print(ph.shape, list(ph.columns)[:25])
ph.team_in_possession_phase_type.value_counts()"""),
    ("md", "## 6. Body pose (25 fps, two matches)"),
    ("code", """with zipfile.ZipFile(pose_zip_path(MID)) as zf:
    name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
    with zf.open(name) as fh:
        for line in fh:
            rec = orjson.loads(line)
            if any(p.get("joints") for p in rec["player_data"]):
                break
p = next(p for p in rec["player_data"] if p.get("joints"))
print("record keys:", sorted(rec.keys()), "| player keys:", sorted(p.keys()))
print(len(p["joints"]), "joints:", sorted(p["joints"]))
print("example joint:", p["joints"]["nose"])"""),
    ("code", """mp = load_match(MID, pose=True)
print("pose rows on 10 fps grid:", len(mp.pose))
print("midHip vs tracking (m):", mp.pose.sync_offset_m.describe(percentiles=[.5, .95]).round(2).to_dict())
print("share > 1 m:", (~mp.pose.sync_ok).mean().round(3))"""),
    ("md", "### Orientation sanity: shoulder normal vs velocity in sprints\n"
           "If the sign were inverted, the angle would cluster near 180°."),
    ("code", """from readpos import pose as po
po_ = mp.pose[mp.pose.sync_ok].merge(mp.players[["frame", "player_id", "vx", "vy", "speed"]],
                                     on=["frame", "player_id"])
fast = po_[po_.speed > 5.5]
yaw = po.facing(fast)
mv = np.arctan2(fast.vy, fast.vx)
for k in ("torso_yaw", "head_yaw", "hip_yaw"):
    d = np.degrees(np.abs(po.wrap(yaw[k].to_numpy() - mv.to_numpy())))
    print(f"{k:9s} median |angle to velocity| {np.nanmedian(d):5.1f} deg, share > 90 deg {np.nanmean(d > 90):.3f}, n={np.isfinite(d).sum()}")"""),
]


def main() -> None:
    cells = []
    for kind, src in CELLS:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {},
             "source": src.splitlines(keepends=True)}
        if kind == "code":
            c |= {"execution_count": None, "outputs": []}
        cells.append(c)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3",
                                                      "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).resolve().parents[1] / "notebooks" / "00_schema_audit.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(out)


if __name__ == "__main__":
    main()
