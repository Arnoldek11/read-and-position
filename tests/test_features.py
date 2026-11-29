import numpy as np
import pandas as pd
import pytest

from readpos.features import FEATURES, SampleConfig, candidate_rows, decision_samples


def _players(n_frames=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for pid, team in [(1, 100), (2, 100), (3, 100), (11, 200), (12, 200), (13, 200)]:
        xy = np.cumsum(rng.normal(scale=0.3, size=(n_frames, 2)), axis=0) + rng.uniform(-20, 20, 2)
        for f in range(n_frames):
            rows.append((f, pid, team, xy[f, 0], xy[f, 1], 1 if team == 100 else -1))
    return pd.DataFrame(rows, columns=["frame", "player_id", "team_id", "x", "y", "attack_dir"])


def _samples():
    pos = pd.DataFrame({"event_id": ["a"], "frame_start": [10], "frame_end": [30], "period": 1,
                        "team_id": [100], "player_id": [1], "end_type": ["pass"],
                        "target_id": pd.array([2], dtype="Int64"), "is_open_play": [True]})
    return decision_samples(pos, SampleConfig(every_k=2, max_lead_s=2.0))


def test_samples_span_lead_window():
    s = _samples()
    assert s.frame.max() == 30 and s.frame.min() == 10
    assert s.lead_s.tolist() == pytest.approx(np.arange(0, 2.01, 0.2))


def test_one_label_per_frame_and_teammates_only():
    rows = candidate_rows(_samples(), _players(), 105.0)
    assert (rows.groupby("sample_id").label.sum() == 1).all()
    assert set(rows.cand_id) <= {2, 3, -1}


def test_features_at_t_ignore_future_frames():
    """Leakage check: perturbing every frame > t leaves the features at t unchanged."""
    s = _samples()
    t = 20
    s = s[s.frame == t]
    base = candidate_rows(s, _players(), 105.0)
    fut = _players()
    fut.loc[fut.frame > t, ["x", "y"]] += 50.0
    after = candidate_rows(s, fut, 105.0)
    pd.testing.assert_frame_equal(base[FEATURES], after[FEATURES])


def test_normalisation_makes_attack_go_plus_x():
    p = _players()
    p.loc[p.team_id == 100, "attack_dir"] = -1  # possessing team attacks -x this half
    p.loc[p.team_id == 200, "attack_dir"] = 1
    flipped = p.copy()
    flipped[["x", "y"]] *= -1  # same play mirrored on the pitch
    flipped["attack_dir"] *= -1
    a = candidate_rows(_samples(), p, 105.0)
    b = candidate_rows(_samples(), flipped, 105.0)
    pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES])
