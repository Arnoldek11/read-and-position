"""What a defender could see, drawn as a 3D scene (perspective camera, matplotlib only).

The scene is rebuilt from tracking (positions) and pose (head yaw): pitch, goals, standing players
with shadows, the ball, and the defender's field of view lit on the grass with the blind spot
behind them dark. The camera sits behind and above the defender, looking where their head points.

World: metres, centred pitch, attack towards +x, z up. Screen: x in [-aspect, aspect], y in
[-1, 1].
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import viz

NEAR = 0.3
SKY, SURROUND = "#f1f2ee", "#c9dcc0"
STRIPES = ("#d5e7cc", "#cbe0c0")
LINE = "#ffffff"
SHADE = "#1a1a1a"


class Camera:
    """Pinhole camera at `C` looking at `T`, with vertical field of view `vfov_deg`."""

    def __init__(self, C, T, vfov_deg: float = 46.0, aspect: float = 16 / 9):
        self.C = np.asarray(C, float)
        f = np.asarray(T, float) - self.C
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 0.0, 1.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.F = 1.0 / np.tan(np.radians(vfov_deg) / 2)
        self.aspect = aspect

    def cam(self, P) -> np.ndarray:
        v = np.atleast_2d(np.asarray(P, float)) - self.C
        return np.c_[v @ self.r, v @ self.u, v @ self.f]

    def screen(self, Q: np.ndarray) -> np.ndarray:
        return np.c_[self.F * Q[:, 0] / Q[:, 2], self.F * Q[:, 1] / Q[:, 2]]

    def point(self, P):
        """Screen position and depth of one world point; (None, None) if behind the camera."""
        Q = self.cam(P)
        if Q[0, 2] < NEAR:
            return None, None
        return self.screen(Q)[0], float(Q[0, 2])


def _swoop(V, d, C1, T1, u):
    """Ease from a high wide view along direction `d` (u = 0) to camera (C1, T1) (u = 1)."""
    e = u * u * (3 - 2 * u)
    return (1 - e) * (V - 25 * d + [0, 0, 45]) + e * C1, (1 - e) * (V + 10 * d) + e * T1


def behind(x: float, y: float, yaw: float, aspect: float, u: float = 1.0,
           vfov_deg: float = 46.0) -> Camera:
    """Camera behind-left of and above the defender, looking along `yaw`. `u` in [0, 1] moves it
    from a high wide view (0) down to that final spot (1) with a smooth ease."""
    V = np.array([x, y, 0.0])
    fw = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    lf = np.array([-fw[1], fw[0], 0.0])
    C, T = _swoop(V, fw, V - 10 * fw + 3 * lf + [0, 0, 8], V + 10 * fw - 2 * lf, u)
    return Camera(C, T, vfov_deg, aspect)


def to_ball(x: float, y: float, ball_xy, aspect: float, u: float = 1.0,
            vfov_deg: float = 46.0) -> Camera:
    """Camera behind-left of and above the defender, looking from them towards the ball, so the
    ball is in frame whether it was in their field of view or in their blind spot."""
    V = np.array([x, y, 0.0])
    B = np.array([ball_xy[0], ball_xy[1], 0.0])
    span = max(float(np.linalg.norm(B - V)), 1.0)
    d = (B - V) / span
    lf = np.array([-d[1], d[0], 0.0])
    C, T = _swoop(V, d, V - 14 * d + 3 * lf + [0, 0, 11.0],
                  V + min(0.4 * span, 9.0) * d - 1.5 * lf, u)
    return Camera(C, T, vfov_deg, aspect)


def ring(ax, cam: Camera, x: float, y: float, color: str, r: float = 1.4, lw: float = 2.6):
    """A ring on the grass around a player or the ball: marks it without hiding anything."""
    line(ax, cam, _arc(x, y, r, n=48, z=0.03), color=color, lw=lw, zorder=8)


def _clip(Q: np.ndarray) -> np.ndarray:
    """Clip a camera-space polygon to the near plane (Sutherland-Hodgman)."""
    out = []
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        if a[2] >= NEAR:
            out.append(a)
        if (a[2] >= NEAR) != (b[2] >= NEAR):
            out.append(a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out)


def poly(ax, cam: Camera, P, **kw):
    from matplotlib.patches import Polygon

    Q = _clip(cam.cam(P))
    if len(Q) >= 3:
        ax.add_patch(Polygon(cam.screen(Q), closed=True, **kw))


def line(ax, cam: Camera, P, **kw):
    Q = cam.cam(P)
    for a, b in zip(Q[:-1], Q[1:], strict=True):
        if a[2] < NEAR and b[2] < NEAR:
            continue
        if a[2] < NEAR:
            a = a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a)
        elif b[2] < NEAR:
            b = b + (NEAR - b[2]) / (a[2] - b[2]) * (a - b)
        s = cam.screen(np.array([a, b]))
        ax.plot(s[:, 0], s[:, 1], solid_capstyle="round", **kw)


def _arc(cx, cy, r, a0=0.0, a1=2 * np.pi, n=72, z=0.0):
    t = np.linspace(a0, a1, n)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t), np.full(n, z)]


def _ground(*xy):
    return np.array([[x, y, 0.0] for x, y in xy])


def pitch(ax, cam: Camera, length: float, width: float, z: float = 1.0):
    hl, hw = length / 2, width / 2
    poly(ax, cam, _ground((-hl - 25, -hw - 25), (hl + 25, -hw - 25), (hl + 25, hw + 25),
                          (-hl - 25, hw + 25)), facecolor=SURROUND, edgecolor="none", zorder=z)
    xs = np.linspace(-hl, hl, 19)
    for i in range(18):
        poly(ax, cam, _ground((xs[i], -hw), (xs[i + 1], -hw), (xs[i + 1], hw), (xs[i], hw)),
             facecolor=STRIPES[i % 2], edgecolor="none", zorder=z)
    kw = dict(color=LINE, lw=1.7, zorder=z + 0.2)
    line(ax, cam, _ground((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)), **kw)
    line(ax, cam, _ground((0, -hw), (0, hw)), **kw)
    line(ax, cam, _arc(0, 0, 9.15), **kw)
    a = np.radians(53.1)
    for s in (1, -1):
        g = s * hl
        line(ax, cam, _ground((g, -20.16), (g - s * 16.5, -20.16), (g - s * 16.5, 20.16),
                              (g, 20.16)), **kw)
        line(ax, cam, _ground((g, -9.16), (g - s * 5.5, -9.16), (g - s * 5.5, 9.16), (g, 9.16)),
             **kw)
        mid = np.pi if s > 0 else 0.0
        line(ax, cam, _arc(g - s * 11, 0, 9.15, mid - a, mid + a, 30), **kw)
        _goal(ax, cam, g)


def _goal(ax, cam: Camera, x: float, z: float = 5.0):
    s, d = np.sign(x), 2.0
    net = dict(facecolor="#ffffff", alpha=0.55, edgecolor="#b8b8b4", lw=0.6, zorder=z)
    P = lambda *p: np.array(p, float)  # noqa: E731
    poly(ax, cam, P([x + s * d, -3.66, 0], [x + s * d, 3.66, 0], [x + s * d, 3.66, 2.0],
                    [x + s * d, -3.66, 2.0]), **net)
    poly(ax, cam, P([x, -3.66, 2.44], [x, 3.66, 2.44], [x + s * d, 3.66, 2.0],
                    [x + s * d, -3.66, 2.0]), **net)
    for y in (-3.66, 3.66):
        poly(ax, cam, P([x, y, 0], [x + s * d, y, 0], [x + s * d, y, 2.0], [x, y, 2.44]), **net)
    frame = P([x, -3.66, 0], [x, -3.66, 2.44], [x, 3.66, 2.44], [x, 3.66, 0])
    line(ax, cam, frame, color="#ffffff", lw=3.2, zorder=z + 0.5)
    line(ax, cam, frame, color="#9a9a96", lw=0.8, zorder=z + 0.6)


def vision(ax, cam: Camera, x: float, y: float, yaw: float, fov_deg: float, r: float = 30.0):
    """Field of view lit on the grass, blind spot dark, green edges."""
    fv = np.radians(fov_deg)
    for a0, a1, face, alpha in ((yaw - fv, yaw + fv, "#ffffff", 0.2),
                                (yaw + fv, yaw + 2 * np.pi - fv, SHADE, 0.42)):
        t = np.linspace(a0, a1, 60)
        P = np.r_[[[x, y, 0.02]], np.c_[x + r * np.cos(t), y + r * np.sin(t), np.full(60, 0.02)]]
        poly(ax, cam, P, facecolor=face, alpha=alpha, edgecolor="none", zorder=2)
    for a in (yaw - fv, yaw + fv):
        line(ax, cam, np.array([[x, y, 0.03], [x + r * np.cos(a), y + r * np.sin(a), 0.03]]),
             color=viz.GREEN, lw=2.4, zorder=2.5)


def figure(ax, cam: Camera, x: float, y: float, face: str, edge: str, num=None,
           txt: str = "#ffffff", height: float = 1.82):
    """A standing player with a shadow. Returns the screen point just above the head, or None."""
    from matplotlib.patches import Circle, Polygon

    base, d = cam.point([x, y, 0.0])
    if base is None:
        return None
    poly(ax, cam, _arc(x + 0.25, y - 0.15, 0.38, n=24), facecolor="#000000", alpha=0.13,
         edgecolor="none", zorder=9)
    neck, _ = cam.point([x, y, height - 0.26])
    head, _ = cam.point([x, y, height - 0.12])
    if neck is None or head is None:
        return None
    w = cam.F * 0.46 / d
    z = 10 + 100 / d  # nearer players on top
    body = np.array([base + [-w * 0.38, 0], base + [w * 0.38, 0], neck + [w * 0.5, 0],
                     neck + [-w * 0.5, 0]])
    ax.add_patch(Polygon(body, closed=True, facecolor=face, edgecolor=edge, lw=0.8, zorder=z))
    ax.add_patch(Circle(head, cam.F * 0.12 / d, facecolor=face, edgecolor=edge, lw=0.8,
                        zorder=z))
    if num is not None and np.isfinite(num) and d < 40:
        ax.text(*(0.45 * base + 0.55 * neck), f"{int(num)}", ha="center", va="center",
                fontsize=float(np.clip(80 * w, 5, 18)), fontweight=800, color=txt,
                zorder=z + 0.01, clip_on=True)
    return head + [0, cam.F * 0.14 / d]


def ball(ax, cam: Camera, x: float, y: float):
    from matplotlib.patches import Circle

    p, d = cam.point([x, y, 0.11])
    if p is None:
        return None
    poly(ax, cam, _arc(x + 0.15, y - 0.1, 0.13, n=16), facecolor="#000000", alpha=0.2,
         edgecolor="none", zorder=9)
    ax.add_patch(Circle(p, max(cam.F * 0.11 / d, 0.013), facecolor="#111111",
                        edgecolor="#ffffff", lw=1.0, zorder=10.5 + 100 / d))
    return p


def draw_view(ax, players: pd.DataFrame, defender_id: int, yaw: float, ball_xy, length: float,
              width: float, fov_deg: float = 100.0, u: float = 1.0, aspect: float | None = None,
              camera: str = "behind", rings: dict | None = None):
    """Draw the whole scene into `ax`. `players`: x, y, is_att, player_id, number (attacking
    frame). camera: 'behind' (over the shoulder, along the head direction; `u` animates the
    swoop) or 'frame' (defender and ball side by side). Returns the camera and screen anchors
    {player_id: above-head point, 'ball': point}. rings: {player_id or 'ball': colour} draws a
    ring on the grass around those."""
    if aspect is None:
        bb = ax.get_position()
        fw, fh = ax.figure.get_size_inches()
        aspect = bb.width * fw / (bb.height * fh)
    me = players[players.player_id == defender_id].iloc[0]
    cam = (to_ball(me.x, me.y, ball_xy, aspect, u) if camera == "ball"
           else behind(me.x, me.y, yaw, aspect, u))
    from matplotlib.patches import Rectangle

    ax.set_xlim(-aspect, aspect)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-aspect, -1), 2 * aspect, 2, facecolor=SKY, edgecolor="none",
                           zorder=0))
    pitch(ax, cam, length, width)
    vision(ax, cam, me.x, me.y, yaw, fov_deg)
    for key, colour in (rings or {}).items():
        if key == "ball" and ball_xy is not None:
            ring(ax, cam, ball_xy[0], ball_xy[1], colour, r=2.4)
        elif key in set(players.player_id):
            r = players[players.player_id == key].iloc[0]
            ring(ax, cam, r.x, r.y, colour)
    anchors = {}
    for r in players.itertuples():
        if not np.isfinite(r.x):
            continue
        if r.player_id == defender_id:
            style = (viz.GREEN, "#ffffff", "#ffffff")
        elif r.is_att:
            style = (viz.DARK, "#ffffff", "#ffffff")
        else:
            style = ("#d2d2ce", "#8e8e8a", viz.DARK)
        top = figure(ax, cam, r.x, r.y, style[0], style[1], getattr(r, "number", None),
                     txt=style[2])
        if top is not None:
            anchors[r.player_id] = top
    if ball_xy is not None:
        p = ball(ax, cam, *ball_xy)
        if p is not None:
            anchors["ball"] = p
    return cam, anchors


def relative_angle(yaw: float, ox: float, oy: float, tx: float, ty: float) -> float:
    """Angle of a target from the head direction, degrees in (-180, 180]; positive = left."""
    a = np.arctan2(ty - oy, tx - ox) - yaw
    return float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))
