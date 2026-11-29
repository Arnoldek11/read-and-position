import numpy as np
import pandas as pd
import pytest
from conftest import skeleton_row

from readpos import pose


@pytest.mark.parametrize("yaw", np.radians([-179, -135, -90, -30, 0, 45, 90, 170, 180]))
def test_head_torso_hip_recover_known_angle(yaw):
    f = pose.facing(pd.DataFrame([skeleton_row(yaw)]))
    for c in ("head_yaw", "torso_yaw", "hip_yaw"):
        assert abs(pose.wrap(f[c][0] - yaw)) < 1e-9, c


def test_head_and_torso_independent():
    f = pose.facing(pd.DataFrame([skeleton_row(np.radians(60), torso_yaw=0.0)]))
    assert np.degrees(f.head_yaw[0]) == pytest.approx(60)
    assert np.degrees(f.torso_yaw[0]) == pytest.approx(0, abs=1e-9)


def test_gating_on_error_and_missing_joint():
    rows = [skeleton_row(0.0, err=30.0), skeleton_row(0.0)]
    rows[1]["nose_x"] = np.nan
    rows[1]["nose_err"] = np.nan
    f = pose.facing(pd.DataFrame(rows))
    assert f.head_yaw.isna().all()
    assert f.torso_yaw.isna().iloc[0] and f.torso_yaw.notna().iloc[1]


def test_collapsed_shoulders_gated():
    r = skeleton_row(0.0)
    r["rShoulder_x"], r["rShoulder_y"] = r["lShoulder_x"], r["lShoulder_y"] - 0.05
    assert pose.facing(pd.DataFrame([r])).torso_yaw.isna().all()


def test_monte_carlo_spread_grows_with_error():
    df = pd.DataFrame([skeleton_row(1.0, err=2.0), skeleton_row(1.0, err=12.0)])
    d = pose.sample_yaw(df, "head", n_draws=4000, rng=np.random.default_rng(1))
    sd = pose.circ_std(d)
    assert sd[0] < sd[1]
    mean = np.arctan2(np.nanmean(np.sin(d), 1), np.nanmean(np.cos(d), 1))
    assert np.all(np.abs(pose.wrap(mean - 1.0)) < 0.05)


def test_shared_noise_is_persistent_across_rows():
    df = pd.DataFrame([skeleton_row(0.5, err=10.0)] * 3)
    z = np.random.default_rng(3).standard_normal((100, 3, 2))
    d = pose.sample_yaw(df, "head", noise=z)
    assert np.allclose(d[0], d[1], equal_nan=True) and np.allclose(d[1], d[2], equal_nan=True)


def test_view_zones():
    obs, yaw = np.zeros(2), 0.0  # looking along +x
    targets = np.array([[10, 0], [10, 10], [-1, 8], [-10, 0]], float)  # 0, 45, 97, 180 deg
    z = pose.view_zone(obs, yaw, targets, pose.FOV(60, 100))
    assert z.tolist() == [0, 0, 1, 2]
    assert pose.view_zone(obs, np.nan, targets[:1]).tolist() == [-1]


def test_angular_velocity_is_causal_and_wraps():
    yaw = pose.wrap(np.radians(np.arange(0, 400, 10.0)))  # 10 deg per frame, crosses +-180
    w = pose.angular_velocity(yaw, fps=10, lag_s=0.5)
    assert np.isnan(w[:5]).all()
    assert np.allclose(np.degrees(w[5:]), 100.0)


def test_velocity_yaw_gates_slow_players():
    y = pose.velocity_yaw([0.0, 3.0], [0.5, 3.0])
    assert np.isnan(y[0]) and y[1] == pytest.approx(np.pi / 4)
