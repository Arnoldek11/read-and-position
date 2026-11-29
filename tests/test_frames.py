import numpy as np
import pandas as pd

from readpos.frames import causal_velocity, normalise_direction, possession_sign


def test_possession_sign(meta):
    ball = pd.DataFrame({"frame": [1, 2, 3, 1001], "period": [1, 1, 1, 2],
                         "poss_group": ["home team", "away team", None, "home team"]})
    s = possession_sign(ball, meta)  # home attacks +x in P1, -x in P2
    assert s.to_dict() == {1: 1, 2: -1, 3: 0, 1001: -1}


def test_normalise_direction_rotates_vectors():
    df = pd.DataFrame({"frame": [1, 2, 3], "x": [10.0, 10.0, 10.0], "y": [5.0, 5.0, 5.0],
                       "vx": [1.0, 1.0, 1.0], "vy": [0.0, 0.0, 0.0]})
    out = normalise_direction(df, pd.Series({1: 1, 2: -1, 3: 0}))
    assert out.x.tolist() == [10, -10, 10] and out.y.tolist() == [5, -5, 5]
    assert out.vx.tolist() == [1, -1, 1]
    assert out.poss_sign.tolist() == [1, -1, 0]
    assert df.x.tolist() == [10, 10, 10]  # input is not modified


def test_causal_velocity_uses_no_future_frames():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"frame": np.arange(30), "player_id": 1,
                       "x": np.cumsum(rng.normal(size=30)), "y": 0.0})
    base = causal_velocity(df)
    future = df.copy()
    future.loc[future.frame > 20, "x"] += 100.0  # perturb the future only
    after = causal_velocity(future)
    assert np.allclose(base.cvx[:21], after.cvx[:21], equal_nan=True)
    assert np.isnan(base.cvx[:3]).all()
