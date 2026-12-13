"""Load SkillCorner match sheet, 10 fps tracking, dynamic events, phases and 25 fps body pose.

Canonical tables (pitch frame, metres, origin at the centre):
    players: frame, period, player_id, team_id, x, y, is_detected, attack_dir,
             vx, vy, ax, ay, speed
    ball:    frame, period, ball_x, ball_y, ball_z, ball_detected, poss_player_id, poss_group
    pose:    frame (tracking clock), player_id, <joint>_x/_y/_err, sync_offset_m, sync_ok

Verified facts this module relies on (docs/data_notes.md):
* Event x/y are rotated 180 deg so the event's team attacks +x; pitch frame = event * attack_dir.
* pose_frame = 2.5 * tracking_frame; player ids are shared between pose and tracking.
* Pose joint x/y are pitch metres; z is centroid-relative and dropped.
"""

from __future__ import annotations

import gzip
import os
import zipfile
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

from readpos.frames import add_kinematics
from readpos.paths import cache_dir, matches_dir, pose_zip_path

POSE_FPS = 25
POSE_MATCHES = (1925299, 1996435)
# SkillCorner role -> defensive line (anything not listed is midfield)
ROLE_LINE = {"CB": "centre-back", "LCB": "centre-back", "RCB": "centre-back",
             "LB": "full-back", "RB": "full-back", "LWB": "full-back", "RWB": "full-back",
             "LW": "forward", "RW": "forward", "CF": "forward", "LF": "forward", "RF": "forward"}
KEY_JOINTS = ("nose", "lEar", "rEar", "lEye", "rEye", "neck", "lShoulder", "rShoulder",
              "midHip", "lHip", "rHip", "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe",
              "rBigToe")


def match_dir(match_id: int, root: Path | None = None) -> Path:
    return Path(root or matches_dir()) / str(match_id)


def available_matches(root: Path | None = None) -> list[int]:
    root = Path(root or matches_dir())
    return sorted(int(p.name) for p in root.iterdir()
                  if p.is_dir() and (p / f"{p.name}_tracking_extrapolated.jsonl").exists())


# ---------------------------------------------------------------------------------------------
# Match sheet


@dataclass
class MatchMeta:
    match_id: int
    home_team_id: int
    away_team_id: int
    pitch_length: float
    pitch_width: float
    periods: pd.DataFrame  # period, start_frame, end_frame
    players: pd.DataFrame  # player_id, team_id, number, short_name, role, position_group
    home_side: list[str]  # per period: "left_to_right" / "right_to_left"

    def attack_dir(self, team_id: int, period: int) -> int:
        """+1 if `team_id` attacks towards +x in `period`, else -1."""
        home_dir = 1 if self.home_side[period - 1] == "left_to_right" else -1
        return home_dir if team_id == self.home_team_id else -home_dir


def load_meta(match_id: int, root: Path | None = None) -> MatchMeta:
    m = orjson.loads((match_dir(match_id, root) / f"{match_id}_match.json").read_bytes())
    players = pd.DataFrame(
        {
            "player_id": p["id"],
            "team_id": p["team_id"],
            "number": p.get("number"),
            "short_name": p.get("short_name"),
            "role": (p.get("player_role") or {}).get("acronym"),
            "position_group": (p.get("player_role") or {}).get("position_group"),
        }
        for p in m["players"]
    )
    periods = pd.DataFrame(m["match_periods"])[["period", "start_frame", "end_frame"]]
    return MatchMeta(
        match_id=match_id,
        home_team_id=m["home_team"]["id"],
        away_team_id=m["away_team"]["id"],
        pitch_length=float(m["pitch_length"]),
        pitch_width=float(m["pitch_width"]),
        periods=periods,
        players=players,
        home_side=list(m["home_team_side"]),
    )


# ---------------------------------------------------------------------------------------------
# Tracking


def read_tracking_jsonl(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse the raw JSONL into (players, ball) tables. Frames without players are skipped."""
    pf, pp, px, py, pdet = [], [], [], [], []
    ball = []
    with open(path, "rb") as fh:
        for line in fh:
            r = orjson.loads(line)
            if not r["player_data"] or r["period"] is None:
                continue
            f = r["frame"]
            for p in r["player_data"]:
                pf.append(f)
                pp.append(p["player_id"])
                px.append(p["x"])
                py.append(p["y"])
                pdet.append(bool(p["is_detected"]))
            b, poss = r["ball_data"], r["possession"]
            ball.append((f, r["period"], b["x"], b["y"], b["z"], b["is_detected"],
                         poss["player_id"], poss["group"]))
    ball_df = pd.DataFrame(ball, columns=["frame", "period", "ball_x", "ball_y", "ball_z",
                                          "ball_detected", "poss_player_id", "poss_group"])
    players = pd.DataFrame({"frame": pf, "player_id": pp, "x": px, "y": py, "is_detected": pdet})
    players = players.merge(ball_df[["frame", "period"]], on="frame", how="left")
    return players, ball_df


def add_attack_dir(players: pd.DataFrame, meta: MatchMeta) -> pd.DataFrame:
    dirs = {(t, p): meta.attack_dir(t, p)
            for t in (meta.home_team_id, meta.away_team_id) for p in meta.periods.period}
    players["attack_dir"] = [dirs.get((t, p), 0) for t, p in
                             zip(players.team_id, players.period, strict=True)]
    return players


def load_tracking(match_id: int, root: Path | None = None, meta: MatchMeta | None = None,
                  use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Canonical (players, ball) tables for one match, cached as parquet."""
    cdir = cache_dir(match_id)
    cp, cb = cdir / "players.parquet", cdir / "ball.parquet"
    if use_cache and cp.exists() and cb.exists():
        return pd.read_parquet(cp), pd.read_parquet(cb)
    meta = meta or load_meta(match_id, root)
    players, ball = read_tracking_jsonl(
        match_dir(match_id, root) / f"{match_id}_tracking_extrapolated.jsonl")
    players = players.merge(meta.players[["player_id", "team_id"]], on="player_id", how="left")
    players = add_kinematics(add_attack_dir(players, meta))
    players = players.sort_values(["frame", "player_id"]).reset_index(drop=True)
    if use_cache:
        cdir.mkdir(parents=True, exist_ok=True)
        players.to_parquet(cp)
        ball.to_parquet(cb)
    return players, ball


# ---------------------------------------------------------------------------------------------
# Dynamic events and phases


def load_events(match_id: int, root: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(match_dir(match_id, root) / f"{match_id}_dynamic_events.csv",
                       low_memory=False)


def load_phases(match_id: int, root: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(match_dir(match_id, root) / f"{match_id}_phases_of_play.csv")


def _to_pitch_frame(df: pd.DataFrame, cols: Iterable[str], side: pd.Series) -> pd.DataFrame:
    """Event coords are in the attacking frame; rotate back to the pitch frame."""
    sign = np.where(side.to_numpy() == "left_to_right", 1, -1)
    df["attack_dir"] = sign
    for c in cols:
        if c in df:
            df[f"{c}_att"] = df[c]
            df[c] = df[c] * sign
    return df


_POSSESSION_COLS = {
    "event_id": "event_id", "match_id": "match_id", "period": "period",
    "frame_start": "frame_start", "frame_end": "frame_end", "player_id": "player_id",
    "team_id": "team_id", "player_position": "player_position", "start_type": "start_type",
    "end_type": "end_type", "player_targeted_id": "target_id", "pass_outcome": "pass_outcome",
    "x_start": "x_start", "y_start": "y_start", "x_end": "x_end", "y_end": "y_end",
    "phase_index": "phase_index", "team_in_possession_phase_type": "phase_type",
    "game_interruption_before": "interruption_before", "carry": "carry",
    "lead_to_shot": "lead_to_shot", "lead_to_goal": "lead_to_goal",
}


def possessions(events: pd.DataFrame) -> pd.DataFrame:
    """One row per `player_possession`; the action is released at `frame_end`."""
    pp = events[events.event_type == "player_possession"]
    cols = {k: v for k, v in _POSSESSION_COLS.items() if k in pp}
    d = pp[list(cols)].rename(columns=cols).copy()
    d = _to_pitch_frame(d, ("x_start", "y_start", "x_end", "y_end"), pp.attacking_side)
    d["target_id"] = d.target_id.astype("Int64")
    d["is_open_play"] = d.interruption_before.isna()
    return d.sort_values("frame_start").reset_index(drop=True)


_OPTION_COLS = {
    "event_id": "option_event_id", "associated_player_possession_event_id": "possession_id",
    "frame_start": "frame_start", "frame_end": "frame_end", "player_id": "option_player_id",
    "player_in_possession_id": "carrier_id", "team_id": "team_id", "period": "period",
    "x_start": "x_start", "y_start": "y_start", "x_end": "x_end", "y_end": "y_end",
    "xthreat": "sc_xthreat", "xpass_completion": "sc_xpass", "passing_option_score": "sc_score",
    "dangerous": "sc_dangerous", "targeted": "targeted", "received": "received",
    "passing_option_at_pass_moment": "at_pass_moment",
}


def passing_options(events: pd.DataFrame) -> pd.DataFrame:
    """Game Intelligence passing options, linked to their possession by `possession_id`.

    Each option is live on [frame_start, frame_end]. `sc_xthreat` / `sc_xpass` are SkillCorner's
    own values for the option (one value per option, not per frame).
    """
    po = events[events.event_type == "passing_option"]
    cols = {k: v for k, v in _OPTION_COLS.items() if k in po}
    d = po[list(cols)].rename(columns=cols).copy()
    d = _to_pitch_frame(d, ("x_start", "y_start", "x_end", "y_end"), po.attacking_side)
    for c in ("targeted", "received", "sc_dangerous", "at_pass_moment"):
        if c in d:
            d[c] = d[c].fillna(False).astype(bool)
    return d.sort_values(["frame_start", "option_event_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Body pose (25 fps), streamed from the Hugging Face zip (~3.3 GB JSON per match)


def iter_pose_records(path: Path) -> Iterator[dict]:
    """Yield pose frame records from a `.jsonl.zip`, `.jsonl.gz` or `.jsonl` file."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
            with zf.open(name) as fh:
                for line in fh:
                    yield orjson.loads(line)
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as fh:
            for line in fh:
                yield orjson.loads(line)


def pose_records_to_table(records: Iterable[dict], joints: tuple[str, ...] = KEY_JOINTS,
                          frame_filter: set[int] | None = None) -> pd.DataFrame:
    """Flatten pose records into one row per player-frame that has joints."""
    cols: dict[str, list] = {"pose_frame": [], "period": [], "player_id": []}
    for j in joints:
        for s in ("x", "y", "err"):
            cols[f"{j}_{s}"] = []
    nan = float("nan")
    for r in records:
        f = r["frame"]
        if frame_filter is not None and f not in frame_filter:
            continue
        for p in r["player_data"]:
            jd = p.get("joints")
            if not jd:
                continue
            cols["pose_frame"].append(f)
            cols["period"].append(r["period"])
            cols["player_id"].append(p["player_id"])
            for j in joints:
                v = jd.get(j)
                if v is None:
                    cols[f"{j}_x"].append(nan)
                    cols[f"{j}_y"].append(nan)
                    cols[f"{j}_err"].append(nan)
                else:
                    cols[f"{j}_x"].append(v["xyz"][0])
                    cols[f"{j}_y"].append(v["xyz"][1])
                    cols[f"{j}_err"].append(v["p90_mae_cm"])
    df = pd.DataFrame(cols)
    for c in df.columns:
        if c.endswith(("_x", "_y", "_err")):
            df[c] = df[c].astype(np.float32)
    return df


def _iter_line_batches(path: Path, batch: int) -> Iterator[list[bytes]]:
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".jsonl"))
        with zf.open(name) as fh:
            buf: list[bytes] = []
            for line in fh:
                buf.append(line)
                if len(buf) == batch:
                    yield buf
                    buf = []
            if buf:
                yield buf


def _parse_batch(lines: list[bytes]) -> pd.DataFrame:
    return pose_records_to_table(orjson.loads(x) for x in lines)


def load_pose25(match_id: int, path: Path | None = None, workers: int | None = None,
                batch: int = 1000, use_cache: bool = True) -> pd.DataFrame:
    """Whole-match 25 fps pose table (cached). JSON parsing runs in a bounded process pool."""
    cp = cache_dir(match_id) / "pose25.parquet"
    if use_cache and cp.exists():
        df = pd.read_parquet(cp)
        if all(f"{j}_x" in df for j in KEY_JOINTS):
            return df  # otherwise the cache predates a joint we now need: rebuild
    path = Path(path or pose_zip_path(match_id))
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if workers <= 1 or path.suffix != ".zip":
        df = pose_records_to_table(iter_pose_records(path))
    else:
        parts: list[pd.DataFrame] = []
        pending: deque = deque()
        with ProcessPoolExecutor(workers) as ex:
            for lines in _iter_line_batches(path, batch):
                pending.append(ex.submit(_parse_batch, lines))
                if len(pending) >= 2 * workers:
                    parts.append(pending.popleft().result())
            parts.extend(f.result() for f in pending)
        df = pd.concat(parts, ignore_index=True)
    if use_cache:
        cp.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cp)
    return df


# ---------------------------------------------------------------------------------------------
# Pose (25 fps) <-> tracking (10 fps)


def tracking_to_pose_frame(t):
    """Pose frame matched to tracking frame(s) t: floor(2.5 t) (at most 0.02 s off)."""
    return np.floor(2.5 * np.asarray(t)).astype(np.int64)


def pose_to_tracking_frame(f):
    """Tracking frame whose matched pose frame is f, or -1 if f is not a matched frame."""
    f = np.asarray(f)
    t = np.ceil(f / 2.5).astype(np.int64)
    return np.where(tracking_to_pose_frame(t) == f, t, -1)


def align_pose_to_tracking(pose: pd.DataFrame, players: pd.DataFrame,
                           max_offset_m: float = 1.0) -> pd.DataFrame:
    """Keep pose rows on the 10 fps grid, join tracking XY, flag sync quality.

    Adds `frame` (tracking clock), `sync_offset_m` (midHip vs tracking XY) and `sync_ok`.
    """
    t = pose_to_tracking_frame(pose.pose_frame.to_numpy())
    out = pose.loc[t >= 0].copy()
    out["frame"] = t[t >= 0]
    out = out.merge(players[["frame", "player_id", "x", "y"]], on=["frame", "player_id"],
                    how="inner")
    out["sync_offset_m"] = np.hypot(out.midHip_x - out.x, out.midHip_y - out.y)
    out["sync_ok"] = out.sync_offset_m <= max_offset_m
    return out.drop(columns=["x", "y"])


# ---------------------------------------------------------------------------------------------
# One-call loader


@dataclass
class Match:
    meta: MatchMeta
    players: pd.DataFrame
    ball: pd.DataFrame
    events: pd.DataFrame
    phases: pd.DataFrame
    pose: pd.DataFrame | None = None  # 10 fps aligned, or None
    pose25: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def match_id(self) -> int:
        return self.meta.match_id

    @property
    def has_pose(self) -> bool:
        return self.pose is not None

    def possessions(self) -> pd.DataFrame:
        return possessions(self.events)

    def passing_options(self) -> pd.DataFrame:
        return passing_options(self.events)


def load_match(match_id: int, pose: bool | None = None, root: Path | None = None,
               use_cache: bool = True) -> Match:
    """Everything for one match. `pose=None` loads pose only if this is a pose match."""
    meta = load_meta(match_id, root)
    players, ball = load_tracking(match_id, root, meta, use_cache=use_cache)
    m = Match(meta, players, ball, load_events(match_id, root), load_phases(match_id, root))
    want_pose = (match_id in POSE_MATCHES) if pose is None else pose
    if want_pose:
        m.pose25 = load_pose25(match_id, use_cache=use_cache)
        m.pose = align_pose_to_tracking(m.pose25, players)
    return m
