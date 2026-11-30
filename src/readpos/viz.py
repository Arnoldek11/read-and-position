"""Figures: accuracy vs lead time (README fig. 2) and the ghost-defender freeze frame (fig. 1).

Colours follow a validated categorical palette (slot 1 blue, slot 2 orange); text and axes stay
in neutral inks; every series is direct-labelled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_lead_curve(metrics: pd.DataFrame, series: dict[str, tuple[str, str]], path,
                    title: str = "", min_lead: float = 0.0):
    """Top-1 accuracy vs time before release with 90% bands.

    metrics: output of predict.metrics_by_lead; series: model -> (label, colour).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for model, (label, colour) in series.items():
        g = metrics[(metrics.model == model) & (metrics.lead_s >= min_lead)].sort_values("lead_s")
        x = -g.lead_s.to_numpy()
        ax.fill_between(x, g.top1_lo, g.top1_hi, color=colour, alpha=0.15, linewidth=0)
        ax.plot(x, g.top1, color=colour, linewidth=2, marker="o", markersize=4)
        ax.annotate(label, (x[0], g.top1.iloc[0]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    _style(ax)
    ax.set_xlabel("time before the pass or shot is released (s)", color=INK2, fontsize=9)
    ax.set_ylabel("top-1 accuracy (next action)", color=INK2, fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(-2.05, 0.45)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_freeze_frame(snap: pd.DataFrame, cands: pd.DataFrame, carrier_xy, info: dict, path,
                      pitch_length: float = 105.0, pitch_width: float = 68.0,
                      carrier_yaw: float | None = None, defender_yaw: float | None = None,
                      fov_deg: float = 100.0, window: tuple | None = None, title: str = ""):
    """Hero figure in the attacking frame (attack +x).

    snap: x, y, is_att, player_id at t; cands: x, y, p, is_shot (Layer 1);
    info: actual_x/y, ghost_x/y, pvl, defender_id, unseen (from optimise.pvl).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    from mplsoccer import Pitch

    pitch = Pitch(pitch_type="skillcorner", pitch_length=pitch_length, pitch_width=pitch_width,
                  line_color="#b5b5b5", linewidth=1, pitch_color="white")
    fig, ax = pitch.draw(figsize=(8, 5.6))
    fig.set_dpi(150)
    cx, cy = carrier_xy
    # pass options: line width and label by probability
    for r in cands[(cands.is_shot == 0) & (cands.p >= 0.03)].itertuples():
        ax.plot([cx, r.x], [cy, r.y], color=BLUE, alpha=0.35, linewidth=1 + 8 * r.p, zorder=2,
                solid_capstyle="round")
        ax.annotate(f"{r.p:.0%}", (r.x, r.y), xytext=(7, 7), textcoords="offset points",
                    fontsize=9, color=INK, zorder=6)
    shot = cands[cands.is_shot == 1]
    if len(shot) and shot.p.iloc[0] >= 0.03:
        ax.annotate(f"shot {shot.p.iloc[0]:.0%}", (pitch_length / 2, 0), xytext=(-48, 14),
                    textcoords="offset points", fontsize=9, color=INK)
    att, dfn = snap[snap.is_att], snap[~snap.is_att]
    ax.scatter(att.x, att.y, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
    ax.scatter(dfn.x, dfn.y, s=70, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=4)
    ax.scatter([cx], [cy], s=150, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)
    if carrier_yaw is not None and np.isfinite(carrier_yaw):
        ax.annotate("", (cx + 4 * np.cos(carrier_yaw), cy + 4 * np.sin(carrier_yaw)), (cx, cy),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5), zorder=6)
    ax_, ay_, gx, gy = info["actual_x"], info["actual_y"], info["ghost_x"], info["ghost_y"]
    if defender_yaw is not None and np.isfinite(defender_yaw):
        th = np.degrees(defender_yaw)
        ax.add_patch(Wedge((ax_, ay_), 12, th - fov_deg, th + fov_deg, color=ORANGE, alpha=0.12,
                           zorder=1, linewidth=0))
    ax.scatter([ax_], [ay_], s=260, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=5)
    ax.scatter([gx], [gy], s=90, facecolor="white", edgecolor=ORANGE, linewidth=1.8,
               linestyle=(0, (2, 1.5)), zorder=5)
    ax.annotate("", (gx, gy), (ax_, ay_), arrowprops=dict(arrowstyle="-|>", color=INK,
                                                         lw=1.2, shrinkA=7, shrinkB=5), zorder=6)
    seen = "outside" if info.get("unseen") else "inside"
    lines = [f"Threat conceded (ETC): {info['etc_actual'] * 1000:.1f} mxG",
             f"Ghost (best reachable spot): {(info['etc_actual'] - info['pvl']) * 1000:.1f} mxG",
             f"PVL {info['pvl'] * 1000:.1f} mxG, of which unseen "
             f"{info.get('pvl_unseen', 0) * 1000:.1f}",
             f"Ball was {seen} the defender's field of view 1 s earlier"]
    ax.text(0.015, 0.985, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, color=INK, linespacing=1.5, zorder=7,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=GRID))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=8, label="attackers"),
         Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", ms=8, label="defenders"),
         Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=10, label="ball carrier / "
                "evaluated defender"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=ORANGE, ms=8, label="ghost position"),
         Line2D([], [], color=BLUE, alpha=0.5, lw=4, label="next-action probability (pose model)"),
         Wedge((0, 0), 1, 0, 90, color=ORANGE, alpha=0.25, label="defender field of view")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3, fontsize=8,
              frameon=False, labelcolor=INK, handlelength=1.6, columnspacing=1.2)
    if window:
        ax.set_xlim(*window[:2])
        ax.set_ylim(*window[2:])
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
