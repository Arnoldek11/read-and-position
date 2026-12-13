"""Figures in the visual language of the SkillCorner open-data material.

Dark green-black background, white pitch lines, neon green players, bold white titles. Colour
roles (validated for colour-vision deficiency on the dark surface; every series is also labelled
directly, so identity never relies on colour alone):
  GREEN  attackers / the pose model (the new information)
  BLUE   defenders / the tracking-only model (the reference)
  CORAL  the defender being evaluated, their ghost and field of view
  TEXT   off-white text; MUTED secondary text; GRID recessive grid lines
No logos or trademarks are used; data credit is given in each figure's subtitle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BG = "#011b04"
GREEN, BLUE, CORAL = "#32fe6b", "#7acbff", "#ff8a80"
TEXT, MUTED, GRID = "#ecebe4", "#8f8f89", "#1d3a21"
LINE = "#ffffff"
CREDIT = "Read & Position · SkillCorner open data, A-League 2024/25"
LINE_COLOURS = {"centre-back": GREEN, "full-back": BLUE, "midfield": CORAL, "forward": TEXT}


def rc() -> dict:
    return {"font.family": ["Arial", "DejaVu Sans"], "text.color": TEXT,
            "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
            "axes.edgecolor": GRID, "figure.facecolor": BG, "axes.facecolor": BG,
            "savefig.facecolor": BG}


def _header(fig, title: str, subtitle: str = CREDIT, y: float = 0.975):
    fig.text(0.5, y, title, ha="center", va="top", fontsize=17, fontweight="bold", color=TEXT)
    fig.text(0.5, y - 0.055, subtitle, ha="center", va="top", fontsize=10.5, color=MUTED)


def _axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(labelsize=9.5, length=0)  # label colours: rc (muted) or set by caller
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- pitch figures

def _pitch(ax, length: float, width: float):
    from mplsoccer import Pitch

    p = Pitch(pitch_type="skillcorner", pitch_length=length, pitch_width=width,
              pitch_color=BG, line_color=LINE, linewidth=1.1, line_alpha=0.6, goal_type="box")
    p.draw(ax=ax)
    return p


def _player(ax, x, y, colour, num, size=330, z=5, edge=LINE):
    ax.scatter([x], [y], s=size, color=colour, edgecolor=edge, linewidth=1.4, zorder=z)
    if num is not None and np.isfinite(num):
        ax.text(x, y, f"{int(num)}", ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=BG, zorder=z + 1)


def draw_frame(ax, snap: pd.DataFrame, cands: pd.DataFrame, carrier_xy, highlights: list[dict],
               length: float = 105.0, width: float = 68.0, carrier_yaw: float | None = None,
               fov_deg: float = 100.0, window: tuple | None = None, min_p: float = 0.03):
    """One frame, attacking frame (attack +x).

    snap: x, y, is_att, player_id, number at t; cands: x, y, p, is_shot (Layer 1);
    highlights: dicts with actual_x/y, ghost_x/y, yaw (t - h, attacking frame), label,
    label_xy (offset in points).
    """
    from matplotlib.patches import Wedge

    _pitch(ax, length, width)
    cx, cy = carrier_xy
    for r in cands[(cands.is_shot == 0) & (cands.p >= min_p)].itertuples():
        ax.plot([cx, r.x], [cy, r.y], color=GREEN, alpha=0.28 + 0.6 * r.p,
                linewidth=1 + 9 * r.p, solid_capstyle="round", zorder=2)
        ax.annotate(f"{r.p:.0%}", (r.x, r.y), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=9.5, fontweight="bold", color=GREEN, zorder=8)
    hl = {(round(h["actual_x"], 2), round(h["actual_y"], 2)) for h in highlights}
    for r in snap.itertuples():
        if (round(r.x, 2), round(r.y, 2)) in hl:
            continue
        _player(ax, r.x, r.y, GREEN if r.is_att else BLUE, getattr(r, "number", None))
    ax.scatter([cx], [cy], s=620, facecolor="none", edgecolor=LINE, linewidth=1.6, zorder=6)
    if carrier_yaw is not None and np.isfinite(carrier_yaw):
        ax.annotate("", (cx + 4.5 * np.cos(carrier_yaw), cy + 4.5 * np.sin(carrier_yaw)),
                    (cx, cy), arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.6,
                                              shrinkA=9), zorder=7)
    for h in highlights:
        ax_, ay_, gx, gy = h["actual_x"], h["actual_y"], h["ghost_x"], h["ghost_y"]
        if h.get("yaw") is not None and np.isfinite(h["yaw"]):
            th = np.degrees(h["yaw"])
            ax.add_patch(Wedge((ax_, ay_), 8, th - fov_deg, th + fov_deg, facecolor=CORAL,
                               alpha=0.13, edgecolor="none", zorder=1))
            ax.add_patch(Wedge((ax_, ay_), 8, th - fov_deg, th + fov_deg, facecolor="none",
                               edgecolor=CORAL, alpha=0.55, linewidth=0.9, linestyle=(0, (3, 3)),
                               zorder=1))
        ax.scatter([gx], [gy], s=330, facecolor="none", edgecolor=CORAL, linewidth=1.8,
                   linestyle=(0, (2, 1.5)), zorder=6)
        ax.annotate("", (gx, gy), (ax_, ay_), arrowprops=dict(arrowstyle="-|>", color=CORAL,
                                                             lw=1.6, shrinkA=10, shrinkB=9),
                    zorder=7)
        _player(ax, ax_, ay_, CORAL, h.get("number"), z=7)
        if not h.get("label"):
            continue
        ax.annotate(h["label"], (ax_, ay_), xytext=h.get("label_xy", (-14, 18)),
                    textcoords="offset points", ha=h.get("ha", "right"), va="center",
                    fontsize=9.5, color=TEXT, linespacing=1.35, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=CORAL,
                              linewidth=1, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.8, shrinkB=10))
    if window:
        ax.set_xlim(*window[:2])
        ax.set_ylim(*window[2:])


def _legend_pitch(fig, y=0.035):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker="o", ls="", color=GREEN, mec=LINE, ms=10, label="attackers"),
         Line2D([], [], marker="o", ls="", color=BLUE, mec=LINE, ms=10, label="defenders"),
         Line2D([], [], marker="o", ls="", color=CORAL, mec=LINE, ms=10,
                label="defender evaluated"),
         Line2D([], [], marker="o", ls="", mfc="none", mec=CORAL, ms=10, mew=1.6,
                label="ghost: best reachable spot"),
         Line2D([], [], color=GREEN, lw=4, alpha=0.7, label="next-action probability"),
         Line2D([], [], color=CORAL, lw=6, alpha=0.3, label="field of view 1 s earlier")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=6, frameon=False,
               fontsize=9.5, labelcolor=TEXT, handletextpad=0.5, columnspacing=1.4)


def fit_window(xs, ys, length: float, width: float, aspect: float = 1.1, pad: float = 7.0,
               min_w: float = 40.0) -> tuple:
    """Window of fixed width/height `aspect` around the points, kept on the pitch (+ margin)."""
    x0, x1 = np.min(xs) - pad, np.max(xs) + pad
    y0, y1 = np.min(ys) - pad, np.max(ys) + pad
    w = max(x1 - x0, (y1 - y0) * aspect, min_w)
    h = w / aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lo_x, hi_x = -length / 2 - 3, length / 2 + 3
    lo_y, hi_y = -width / 2 - 2, width / 2 + 2
    if x1 > length / 2 - 30:  # action near goal: keep the goal line in view
        cx = hi_x - w / 2
    cx = np.clip(cx, lo_x + w / 2, hi_x - w / 2) if w < hi_x - lo_x else 0.0
    cy = np.clip(cy, lo_y + h / 2, hi_y - h / 2) if h < hi_y - lo_y else 0.0
    return (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)


def plot_hero(path, title: str, subtitle: str, panels: list[dict]):
    """Side-by-side frames; each panel dict: frame (draw_frame kwargs), title, caption, ball0."""
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        n = len(panels)
        fig = plt.figure(figsize=(8.2 * n, 9.2), dpi=150)
        gap, left, w = 0.02, 0.015, (0.97 - 0.02 * (n - 1)) / n
        for i, pnl in enumerate(panels):
            ax = fig.add_axes([left + i * (w + gap), 0.1, w, 0.68])
            draw_frame(ax, **pnl["frame"])
            if pnl.get("ball0") is not None:
                bx, by = pnl["ball0"]
                ax.scatter([bx], [by], s=46, color=LINE, edgecolor=BG, linewidth=1, zorder=9)
                ax.annotate("ball 1 s earlier", (bx, by), xytext=(8, -12),
                            textcoords="offset points", fontsize=8.5, color=MUTED, zorder=9)
            ax.text(0, 1.105, pnl["title"], transform=ax.transAxes, fontsize=15,
                    fontweight="bold", color=CORAL, va="bottom")
            ax.text(0, 1.015, pnl["caption"], transform=ax.transAxes, fontsize=10.5,
                    color=TEXT, va="bottom", linespacing=1.4)
        _header(fig, title, subtitle)
        _legend_pitch(fig, y=0.02)
        fig.savefig(path)
        plt.close(fig)


# --------------------------------------------------------------------------- charts

def lead_curve(ax, metrics: pd.DataFrame, series: dict[str, tuple[str, str]],
               min_lead: float = 0.0):
    """Top-1 accuracy vs seconds before release, 90% bands, labels at the line ends."""
    for model, (label, colour) in series.items():
        g = metrics[(metrics.model == model) & (metrics.lead_s >= min_lead)].sort_values("lead_s")
        x = -g.lead_s.to_numpy()
        ax.fill_between(x, g.top1_lo, g.top1_hi, color=colour, alpha=0.16, linewidth=0)
        ax.plot(x, g.top1, color=colour, linewidth=2.4)
        ax.scatter(x, g.top1, s=34, color=colour, edgecolor=BG, linewidth=1.5, zorder=4)
        ax.annotate(label, (x[0], g.top1.iloc[0]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=10.5, fontweight="bold", color=colour)
    _axes(ax)
    ax.grid(axis="x", visible=False)
    ax.axvspan(-0.8, -0.3, color=LINE, alpha=0.04, linewidth=0)
    ax.text(-0.55, 0.305, "defender can\nstill react", ha="center", va="bottom", fontsize=8.5,
            color=MUTED)
    ax.set_xlabel("seconds before the pass or shot is released", fontsize=10)
    ax.set_ylabel("next action predicted correctly (top-1)", fontsize=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(-2.1, 0.75)
    ax.set_xticks([-2, -1.5, -1, -0.5, 0])
    ax.set_ylim(0.28, 0.68)


def team_share(ax, teams: pd.DataFrame, league: float | None = None):
    """Recoverable share of threat conceded per team, 90% CI, sorted."""
    t = teams.sort_values("recoverable_share")
    y = np.arange(len(t))
    ax.hlines(y, t.share_lo * 100, t.share_hi * 100, color=BLUE, alpha=0.55, linewidth=2.2)
    ax.scatter(t.recoverable_share * 100, y, s=70, color=BLUE, edgecolor=BG, linewidth=1.5,
               zorder=3)
    labels = [f"{n}  ({m})" for n, m in zip(t.team, t.matches, strict=True)]
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.tick_params(axis="y", labelcolor=TEXT)
    if league is not None:
        ax.axvline(league * 100, color=GREEN, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(league * 100, len(t) - 0.35, f" league {league:.1%}", color=GREEN,
                fontsize=9.5, va="bottom")
    _axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("threat one better-placed defender would have removed (%)", fontsize=10)
    ax.set_ylim(-0.7, len(t) - 0.1)


def plot_results(metrics: pd.DataFrame, teams: pd.DataFrame | None, path,
                 league: float | None = None):
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        if teams is None:
            fig, ax1 = plt.subplots(figsize=(8, 5.6), dpi=150)
            fig.subplots_adjust(top=0.80, bottom=0.12, left=0.11, right=0.86)
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=150,
                                           gridspec_kw={"width_ratios": [1.15, 1]})
            fig.subplots_adjust(top=0.80, bottom=0.12, left=0.06, right=0.98, wspace=0.42)
        lead_curve(ax1, metrics, {"pose": ("tracking + body pose", GREEN),
                                  "base": ("tracking only", BLUE)})
        ax1.set_title("A · Body pose reads the pass earlier", loc="left", fontsize=12.5,
                      fontweight="bold", color=TEXT, pad=12)
        if teams is not None:
            team_share(ax2, teams, league)
            ax2.set_title("B · Threat lost to positioning, by team", loc="left",
                          fontsize=12.5, fontweight="bold", color=TEXT, pad=12)
        _header(fig, "Seeing the next action coming, and what positioning costs",
                CREDIT + "  ·  A: 2 pose matches, held out  ·  B: 20 matches, (n) = matches "
                "per team, 90% CI")
        fig.savefig(path)
        plt.close(fig)


def plot_perception(path, velocity: tuple[float, float], pose: tuple[float, float],
                    head_err_median: float, head_err_gt90: float):
    """Unseen share of defender-frames and of PVL: direction of travel vs pose head yaw."""
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
        fig.subplots_adjust(top=0.76, bottom=0.14, left=0.25, right=0.95)
        cats = ["defender-frames\nwhere ball unseen", "share of PVL\nthat is unseen"]
        y = np.arange(2)
        for k, (vals, lab, col) in enumerate([(velocity, "direction of travel", BLUE),
                                               (pose, "body pose (head)", GREEN)]):
            yy = y + (0.2 if k == 0 else -0.2)
            ax.barh(yy, np.array(vals) * 100, height=0.36, color=col)
            for v, yv in zip(vals, yy, strict=True):
                ax.text(v * 100 + 0.25, yv, f"{v:.1%}  {lab}", va="center", fontsize=10,
                        color=TEXT)
        ax.set_yticks(y, cats, fontsize=10.5)
        ax.invert_yaxis()
        _axes(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 19)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.tick_params(axis="y", labelcolor=TEXT)
        _header(fig, "Without pose, the cost of not seeing is overstated 3–5×",
                f"Direction of travel vs head yaw: median {head_err_median:.0f}° apart, "
                f">90° in {head_err_gt90:.0%} of frames  ·  {CREDIT}", y=0.96)
        fig.savefig(path)
        plt.close(fig)


def plot_phase(path, shares: dict[str, float], league: float,
               frames: dict[str, int] | None = None):
    import matplotlib.pyplot as plt

    names = {"defending_direct": "vs direct play", "defending_transition": "transition",
             "low_block": "low block", "defending_set_play": "set play",
             "defending_quick_break": "quick break", "chaotic": "chaotic",
             "medium_block": "medium block", "high_block": "high block"}
    frames = frames or {}
    s = pd.Series({names[k] + (f"  (n={frames[k]:,})" if k in frames else ""): v
                   for k, v in shares.items() if k in names}).sort_values()
    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
        fig.subplots_adjust(top=0.78, bottom=0.12, left=0.27, right=0.95)
        ax.barh(s.index, s * 100, color=BLUE, height=0.62)
        for i, v in enumerate(s):
            ax.text(v * 100 + 0.2, i, f"{v:.1%}", va="center", fontsize=10, color=TEXT)
        ax.axvline(league * 100, color=GREEN, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(league * 100, len(s) - 0.4, f" all phases {league:.1%}", color=GREEN,
                fontsize=9.5)
        ax.tick_params(axis="y", labelsize=10.5, labelcolor=TEXT)
        _axes(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("threat one better-placed defender would have removed (%)", fontsize=10)
        _header(fig, "Positioning costs most against direct play and in transition",
                "Defending team's phase of play, n = frames  ·  " + CREDIT, y=0.96)
        fig.savefig(path)
        plt.close(fig)


def plot_team_lines(path, lines: pd.DataFrame):
    """Stacked share of each team's recoverable threat by line of the responsible defender."""
    import matplotlib.pyplot as plt

    order = ["centre-back", "full-back", "midfield", "forward"]
    t = lines.sort_values("centre-back")
    with plt.rc_context(rc()):
        fig, ax = plt.subplots(figsize=(10, 6.4), dpi=150)
        fig.subplots_adjust(top=0.8, bottom=0.1, left=0.2, right=0.97)
        left = np.zeros(len(t))
        for c in order:
            v = t[c].to_numpy() * 100
            ax.barh(t.team, v, left=left, color=LINE_COLOURS[c], height=0.66,
                    edgecolor=BG, linewidth=2, label=c)
            for i, (lv, vv) in enumerate(zip(left, v, strict=True)):
                if vv >= 9:
                    ax.text(lv + vv / 2, i, f"{vv:.0f}", ha="center", va="center",
                            fontsize=8.5, color=BG, fontweight="bold")
            left += v
        ax.tick_params(axis="y", labelsize=10, labelcolor=TEXT)
        _axes(ax)
        ax.grid(False)
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of the team's recoverable threat (%)", fontsize=10)
        ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False,
                  fontsize=10, labelcolor=TEXT)
        _header(fig, "Who holds the positioning cost?",
                "Line of the defender whose best move removes most threat  ·  " + CREDIT,
                y=0.97)
        fig.savefig(path)
        plt.close(fig)
