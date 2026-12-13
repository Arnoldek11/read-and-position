import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from readpos import view3d  # noqa: E402


def test_camera_centre_and_behind():
    cam = view3d.Camera([0, 0, 2], [10, 0, 2])
    p, d = cam.point([20, 0, 2])
    assert np.allclose(p, [0, 0]) and np.isclose(d, 20)
    left, _ = cam.point([20, 5, 2])
    assert left[0] < 0  # +y is to the camera's left when looking along +x
    assert cam.point([-5, 0, 2]) == (None, None)


def test_clip_keeps_front_part():
    Q = np.array([[-1, 0, -1.0], [1, 0, -1.0], [1, 0, 5.0], [-1, 0, 5.0]])
    out = view3d._clip(Q)
    assert len(out) == 4 and out[:, 2].min() >= view3d.NEAR - 1e-9


def test_relative_angle_sign():
    assert np.isclose(view3d.relative_angle(0.0, 0, 0, 0, 1), 90)  # left
    assert np.isclose(view3d.relative_angle(0.0, 0, 0, 0, -1), -90)  # right
    assert abs(view3d.relative_angle(0.0, 0, 0, -1, 0)) == 180


def test_draw_view_returns_anchors():
    players = pd.DataFrame({"x": [0.0, 8.0, -3.0], "y": [0.0, 1.0, -2.0],
                            "is_att": [False, True, True], "player_id": [1, 2, 3],
                            "number": [4.0, 9.0, 10.0]})
    fig = plt.figure(figsize=(8, 3))
    ax = fig.add_axes([0, 0, 1, 1])
    cam, anchors = view3d.draw_view(ax, players, 1, 0.0, (20.0, 0.0), 105, 68)
    assert 1 in anchors and 2 in anchors and "ball" in anchors
    assert 3 not in anchors or cam.point([-3, -2, 0])[0] is not None
    plt.close(fig)
