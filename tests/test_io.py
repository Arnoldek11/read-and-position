import numpy as np
import pandas as pd
import pytest
from conftest import skeleton_row

from readpos.io import (
    align_pose_to_tracking,
    passing_options,
    pose_records_to_table,
    pose_to_tracking_frame,
    possessions,
    tracking_to_pose_frame,
)


def test_frame_mapping_roundtrip():
    t = np.arange(0, 1000)
    f = tracking_to_pose_frame(t)
    assert np.array_equal(pose_to_tracking_frame(f), t)
    assert np.array_equal(f[::2], 5 * t[::2] // 2)
    unmatched = np.setdiff1d(np.arange(f.max()), f)
    assert np.all(pose_to_tracking_frame(unmatched) == -1)
    assert len(f) / (f.max() + 1) == pytest.approx(0.4, abs=0.01)


def test_align_and_sync_flag():
    rows = []
    for pf in range(0, 26):
        r = skeleton_row(0.0, cx=1.0, cy=2.0)
        r |= {"pose_frame": pf, "period": 1, "player_id": 7}
        rows.append(r)
    tr = pd.DataFrame({"frame": range(11), "player_id": 7, "x": 1.0, "y": 2.0})
    tr.loc[tr.frame == 4, "x"] = 3.5  # 2.5 m off -> not synced
    a = align_pose_to_tracking(pd.DataFrame(rows), tr)
    assert sorted(a.frame) == list(range(11))
    assert a.set_index("frame").sync_ok.to_dict() == {i: i != 4 for i in range(11)}


def test_pose_records_skip_null_joints():
    recs = [{"frame": 5, "period": 1, "player_data": [
        {"player_id": 1, "joints": None},
        {"player_id": 2, "joints": {"nose": {"xyz": [1, 2, 1.7], "p90_mae_cm": 7.0}}},
    ]}]
    df = pose_records_to_table(recs)
    assert list(df.player_id) == [2]
    assert df.nose_x.iloc[0] == 1 and np.isnan(df.lEar_x.iloc[0])


def _events():
    return pd.DataFrame({
        "event_id": ["8_1", "8_2", "7_0", "7_1"],
        "event_type": ["player_possession", "player_possession", "passing_option",
                       "passing_option"],
        "match_id": 1, "period": 1, "frame_start": [10, 20, 10, 21],
        "frame_end": [15, 25, 15, 24], "player_id": [1, 2, 3, 4], "team_id": [100, 200, 100, 200],
        "attacking_side": ["left_to_right", "right_to_left", "left_to_right", "right_to_left"],
        "x_start": 10.0, "y_start": 5.0, "x_end": 12.0, "y_end": -3.0,
        "player_targeted_id": [3, None, None, None], "end_type": ["pass", "pass", None, None],
        "game_interruption_before": [None, "throw_in_for", None, None],
        "associated_player_possession_event_id": [None, None, "8_1", "8_2"],
        "player_in_possession_id": [None, None, 1, 2],
        "xthreat": [None, None, 0.01, 0.02], "xpass_completion": [None, None, 0.9, 0.5],
        "targeted": [None, None, True, False], "received": [None, None, True, False],
    })


def test_possession_coords_rotated_back_to_pitch_frame():
    d = possessions(_events()).set_index("event_id")
    assert (d.loc["8_1", ["x_start", "y_start"]] == [10.0, 5.0]).all()
    assert (d.loc["8_2", ["x_start", "y_start", "y_end"]] == [-10.0, -5.0, 3.0]).all()
    assert d.loc["8_2", "x_start_att"] == 10.0
    assert bool(d.loc["8_1", "is_open_play"]) and not bool(d.loc["8_2", "is_open_play"])


def test_passing_options_linked_and_rotated():
    o = passing_options(_events()).set_index("option_event_id")
    assert o.loc["7_0", "possession_id"] == "8_1" and o.loc["7_1", "possession_id"] == "8_2"
    assert o.loc["7_1", "x_start"] == -10.0 and o.loc["7_0", "x_start"] == 10.0
    assert o.targeted.dtype == bool and bool(o.loc["7_0", "targeted"])
