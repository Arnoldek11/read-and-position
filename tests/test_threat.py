import numpy as np
import pytest

from readpos.threat import (
    PassPhysics,
    ThreatModel,
    etc,
    fit_value_grid,
    n_blocking,
    pass_margins,
    shot_geometry,
    static_time,
)


def _model():
    m = ThreatModel(pitch_length=105.0)
    m.xg_coef = np.array([-0.4, -1.1, 0.5, -0.15])
    m.pass_coef = np.array([0.3, 1.2, 0.7, 0.3])
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-52, 52, 5000), rng.uniform(-34, 34, 5000)
    m.v_grid = fit_value_grid(x, y, np.exp((x - 52.5) / 15))
    return m


def test_static_time_reach_and_reaction():
    ph = PassPhysics()
    t = static_time(np.array([[0.0, 0.0]]), np.array([[0.5, 0.0], [3.0, 0.0]]), ph)
    assert t[0, 0] == pytest.approx(ph.reaction_s)  # already within reach
    assert t[0, 1] == pytest.approx(ph.reaction_s + np.sqrt(2 * 2.0 / ph.a_max))


def test_defender_on_lane_cuts_margin():
    src, dst = np.array([0.0, 0.0]), np.array([20.0, 0.0])
    far = np.array([[10.0, 15.0]])
    near = np.array([[10.0, 0.5]])
    lane_far, _ = pass_margins(src, dst, far)
    lane_near, _ = pass_margins(src, dst, near)
    assert lane_near < 0 < lane_far


def test_nan_padded_defenders_are_ignored():
    src, dst = np.array([0.0, 0.0]), np.array([20.0, 0.0])
    a = pass_margins(src, dst, np.array([[10.0, 5.0]]))
    b = pass_margins(src, dst, np.array([[10.0, 5.0], [np.nan, np.nan]]))
    assert np.allclose(a, b)


def test_blocking_triangle_and_shot_geometry():
    car = np.array([40.0, 0.0])
    defs = np.array([[45.0, 0.0], [45.0, 10.0], [np.nan, np.nan]])
    assert n_blocking(car, defs, 52.5) == 1
    dist, ang = shot_geometry(np.array([[42.5, 0.0], [42.5, 20.0]]), 52.5)
    assert dist[0] == pytest.approx(10.0) and ang[0] > ang[1]


def test_value_grid_increases_toward_goal():
    m = _model()
    v = m.value(np.array([[-30.0, 0.0], [0.0, 0.0], [40.0, 0.0]]))
    assert v[0] < v[1] < v[2]


def test_etc_vectorised_matches_loop_and_reacts_to_defender():
    m = _model()
    p = np.array([0.6, 0.3, 0.1])
    is_shot = np.array([0, 0, 1])
    cand = np.array([[35.0, 5.0], [20.0, -15.0], [np.nan, np.nan]])
    carrier = np.array([25.0, 0.0])
    defs = np.array([[40.0, 8.0], [30.0, -10.0], [48.0, 0.0]])
    grid = np.array([[40.0, 8.0], [30.0, 2.5], [45.0, 0.0]])  # candidate spots for defender 0
    layouts = np.repeat(defs[None], len(grid), axis=0)
    layouts[:, 0] = grid
    vec = etc(m, p, is_shot, cand, carrier, layouts)
    loop = [etc(m, p, is_shot, cand, carrier, layouts[i]) for i in range(len(grid))]
    assert np.allclose(vec, loop)
    assert vec[1] < vec[0]  # stepping into the main pass lane lowers threat
