import numpy as np
import pytest

from readpos.reach import ReachParams, local_grid, reachable_mask, time_to_reach


def test_time_to_reach_standing_start_matches_kinematics():
    p = ReachParams(v_max=7.0, a_max=4.0, reaction_s=0.0)
    # 2 m from rest stays in the acceleration phase: t = sqrt(2 d / a)
    assert time_to_reach([0, 0], [0, 0], np.array([2.0, 0.0]), p) == pytest.approx(1.0)
    # 30 m: accelerate for 1.75 s over 6.125 m, then cruise
    t = time_to_reach([0, 0], [0, 0], np.array([30.0, 0.0]), p)
    assert t == pytest.approx(1.75 + (30 - 6.125) / 7.0)


def test_running_start_helps_forward_not_backward():
    p = ReachParams(reaction_s=0.0)
    fwd = time_to_reach([0, 0], [5, 0], np.array([5.0, 0.0]), p)
    back = time_to_reach([0, 0], [5, 0], np.array([-5.0, 0.0]), p)
    assert fwd < back


def test_unseen_shrinks_reachable_set():
    g = local_grid([0, 0], radius_m=8, step_m=0.5)
    seen = reachable_mask([0, 0], [0, 0], g, 1.0)
    unseen = reachable_mask([0, 0], [0, 0], g, 1.0, unseen=True)
    assert unseen.sum() < seen.sum()
    assert np.all(seen[unseen])  # the unseen set is a subset of the seen set


def test_fit_window_keeps_aspect_and_points():
    from readpos.viz import fit_window

    xs, ys = np.array([30.0, 45.0, 50.0]), np.array([-10.0, 5.0, 20.0])
    x0, x1, y0, y1 = fit_window(xs, ys, 105.0, 68.0, aspect=1.0)
    assert abs((x1 - x0) - (y1 - y0)) < 1e-9
    assert x0 <= xs.min() and x1 >= 52.5  # near goal: goal line kept in view
    assert y0 <= ys.min() and y1 >= ys.max()
