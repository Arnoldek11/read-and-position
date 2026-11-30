"""PVL invariants on a tiny synthetic match (no SkillCorner data)."""

import numpy as np
import pandas as pd
import pytest
from test_threat import _model

from readpos.io import Match
from readpos.optimise import GhostConfig, pvl


def _match(meta, defender_vel=(0.0, 0.0)):
    # team 100 attacks +x (period 1); team 200 defends. Frames 0..20, everyone static except
    # an optional velocity for defender 12 (used as orientation when there is no pose).
    rows = []
    pos = {1: (25.0, 0.0), 2: (35.0, 5.0), 3: (20.0, -15.0),
           11: (50.0, 0.0), 12: (40.0, 8.0), 13: (30.0, -10.0)}
    for f in range(21):
        for pid, (x, y) in pos.items():
            team = 100 if pid < 10 else 200
            vx, vy = defender_vel if pid == 12 else (0.0, 0.0)
            rows.append((f, pid, team, x, y, vx, vy, 1 if team == 100 else -1, 1))
    players = pd.DataFrame(rows, columns=["frame", "player_id", "team_id", "x", "y", "vx", "vy",
                                          "attack_dir", "period"])
    ball = pd.DataFrame({"frame": range(21), "ball_x": 25.0, "ball_y": 0.0})
    return Match(meta, players, ball, pd.DataFrame(), pd.DataFrame())


def _rows():
    return pd.DataFrame({
        "sample_id": 0, "possession_id": "p0", "lead_s": 0.6, "frame": 20, "team_id": 100,
        "sign": 1, "cand_id": [2, 3, -1], "is_shot": [0, 0, 1], "x": [35.0, 20.0, np.nan],
        "y": [5.0, -15.0, np.nan], "c_x": 25.0, "c_y": 0.0, "p": [0.6, 0.3, 0.1]})


def test_pvl_invariants(meta):
    r = pvl(_match(meta), _rows(), _model(), cfg=GhostConfig(orientation="none"))
    assert set(r.defender_id) == {12, 13}  # goalkeeper (11) excluded
    assert (r.pvl >= -1e-12).all() and (r.pvl_unseen >= -1e-12).all()
    assert np.allclose(r.pvl, r.pvl_misplaced + r.pvl_unseen)
    assert not r.unseen.any()  # unknown orientation counts as seen
    assert (r.pvl_unseen == 0).all()


def test_defender_facing_away_is_unseen_and_loses_reach(meta):
    # defender 12 at (40, 8) running towards +x, i.e. away from the ball at (25, 0)
    r = pvl(_match(meta, defender_vel=(3.0, 0.0)), _rows(), _model(),
            cfg=GhostConfig(orientation="velocity"))
    d = r.set_index("defender_id").loc[12]
    assert bool(d.unseen) and d.orient_src == "velocity"
    assert d.n_reach_perc < d.n_reach
    assert d.pvl_misplaced <= d.pvl + 1e-12


def test_ghost_never_worse_than_actual(meta):
    r = pvl(_match(meta), _rows(), _model(), cfg=GhostConfig(orientation="none"))
    assert (r.pvl >= 0).all()
    moved = np.hypot(r.ghost_x - r.actual_x, r.ghost_y - r.actual_y)
    assert (moved <= GhostConfig().reach.v_max * GhostConfig().horizon_s + 1.0 + 1e-9).all()
    assert r.etc_actual.iloc[0] == pytest.approx(r.etc_actual.iloc[1])
