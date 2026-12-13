"""Figures in a clean analyst-report style.

White canvas, a thin green accent bar beside a two-weight headline (heavy italic + regular),
grey "pill" tags for the context, grey context marks with the focus in bright green, dashed
sample-average lines, axis titles with the unit in grey, footnote bottom-left and the project
wordmark bottom-right. Typeface: Barlow (SIL OFL, bundled in assets/fonts). Data credit in every
footnote; no third-party logos. Every figure is 16:9 so it can go straight into slides/video.

Colour roles: GREEN = the focus (pose model, highlighted players, evaluated defender, ghost);
DARK = the reference series (tracking only) and attackers on the pitch; DOT = context.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BG, INK, INK2, MUTED = "#ffffff", "#111111", "#5c5c5c", "#9b9b9b"
GRID, DOT, PILL = "#e6e6e6", "#d5d5d5", "#efefef"
GREEN, GREEN_SOFT, DARK = "#00c800", "#8fe08f", "#2e2e2e"
PITCH_LINE = "#cfcfcf"
WORDMARK = "READ & POSITION"
DATA_NOTE = "Data: SkillCorner open data (A-League 2024/25)."
FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
W, H = 12.8, 7.2  # 16:9


def _fonts() -> str:
    from matplotlib import font_manager

    ok = False
    for f in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
        ok = True
    return "Barlow" if ok else "DejaVu Sans"


def rc() -> dict:
    fam = _fonts()
    return {"font.family": fam, "text.color": INK, "axes.labelcolor": INK,
            "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": INK,
            "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
            "font.size": 11}


def _new(figsize=(W, H)):
    import matplotlib.pyplot as plt

    return plt.figure(figsize=figsize, dpi=150)


def _extent(fig, t):
    r = fig.canvas.get_renderer()
    return t.get_window_extent(r).transformed(fig.transFigure.inverted())


def header(fig, bold: str, regular: str = "", tags: tuple[str, ...] = (), top: float = 0.955):
    """Accent bar + two-weight headline + pill tags. Returns the y below the header."""
    from matplotlib.patches import Rectangle

    x0 = 0.045
    t1 = fig.text(x0, top, bold, fontsize=30, fontweight=800, fontstyle="italic", color=INK,
                  va="top", ha="left")
    e1 = _extent(fig, t1)
    if regular:
        fig.text(e1.x1 + 0.008, top, regular, fontsize=30, fontweight=400, color=INK, va="top",
                 ha="left")
    y_tags = e1.y0 - 0.035
    x = x0
    for tag in tags:
        t = fig.text(x + 0.006, y_tags, tag.upper(), fontsize=11.5, color=INK2, va="top",
                     ha="left", bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9",
                                         facecolor=PILL, edgecolor="none"))
        x = _extent(fig, t).x1 + 0.02
    bottom = (y_tags - 0.06) if tags else e1.y0 - 0.02
    fig.add_artist(Rectangle((x0 - 0.018, bottom + 0.01), 0.0028, top - bottom - 0.01,
                             transform=fig.transFigure, color=GREEN_SOFT, linewidth=0))
    return bottom


def footer(fig, note: str = ""):
    if note:
        fig.text(0.045, 0.046, note, fontsize=9.5, color=INK2, ha="left", va="bottom")
    fig.text(0.045, 0.02, DATA_NOTE, fontsize=9.5, color=INK2, ha="left", va="bottom")
    fig.text(0.965, 0.026, WORDMARK, fontsize=15, fontweight=800, fontstyle="italic",
             color=INK, ha="right", va="bottom")


def axis_title(ax, which: str, main: str, unit: str = ""):
    """Axis title with the unit in grey (two text objects)."""
    fig = ax.figure
    if which == "x":
        lab = ax.set_xlabel(main + ("  " if unit else ""), fontsize=13.5, color=INK, labelpad=10)
    else:
        lab = ax.set_ylabel(main + ("  " if unit else ""), fontsize=13.5, color=INK,
                            labelpad=10)
    if unit:
        fig.canvas.draw()
        e = _extent(fig, lab)
        if which == "x":
            fig.text(e.x1, (e.y0 + e.y1) / 2, unit, fontsize=13.5, color=MUTED, va="center",
                     ha="left")
        else:
            fig.text((e.x0 + e.x1) / 2, e.y1, unit, fontsize=13.5, color=MUTED, va="bottom",
                     ha="center", rotation=90)


def _axes(ax, grid: str = "both"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.tick_params(labelsize=11, length=0, pad=6)
    if grid in ("both", "y"):
        ax.grid(axis="y", color=GRID, linewidth=0.9)
    if grid in ("both", "x"):
        ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def _avg_line(ax, value: float, axis: str, label: str = "Sample Avg"):
    if axis == "x":
        ax.axvline(value, color=DARK, linewidth=1.1, linestyle=(0, (3, 3)), zorder=1)
        ax.annotate(label, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10,
                    fontweight=700, color=INK)
    else:
        ax.axhline(value, color=DARK, linewidth=1.1, linestyle=(0, (3, 3)), zorder=1)
        ax.annotate(label, (0.0, value), xycoords=("axes fraction", "data"), xytext=(4, 4),
                    textcoords="offset points", ha="left", va="bottom", fontsize=10,
                    fontweight=700, color=INK)


def _save(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------------- pitch frames

def _pitch(ax, length: float, width: float, vertical: bool = False, half: bool = False):
    from mplsoccer import Pitch, VerticalPitch

    cls = VerticalPitch if vertical else Pitch
    p = cls(pitch_type="skillcorner", pitch_length=length, pitch_width=width, pitch_color=BG,
            line_color=PITCH_LINE, linewidth=1.2, goal_type="box", half=half)
    p.draw(ax=ax)
    return p


def _player(ax, x, y, face, num, txt, size=300, z=5, edge=BG):
    ax.scatter([x], [y], s=size, color=face, edgecolor=edge, linewidth=1.6, zorder=z)
    if num is not None and np.isfinite(num):
        ax.text(x, y, f"{int(num)}", ha="center", va="center", fontsize=8.5, fontweight=700,
                color=txt, zorder=z + 1, clip_on=True)


def draw_frame(ax, snap: pd.DataFrame, cands: pd.DataFrame, carrier_xy, highlights: list[dict],
               length: float = 105.0, width: float = 68.0, carrier_yaw: float | None = None,
               fov_deg: float = 100.0, window: tuple | None = None, min_p: float = 0.03,
               ball0=None):
    """One frame in the attacking frame (attack +x). Attackers dark, defenders grey, the
    evaluated defender and their ghost green; pass lines dark with width ~ probability."""
    from matplotlib.patches import Wedge

    _pitch(ax, length, width)
    cx, cy = carrier_xy
    for r in cands[(cands.is_shot == 0) & (cands.p >= min_p)].itertuples():
        ax.plot([cx, r.x], [cy, r.y], color=DARK, alpha=0.18 + 0.55 * r.p,
                linewidth=1 + 9 * r.p, solid_capstyle="round", zorder=2)
        ax.annotate(f"{r.p:.0%}", (r.x, r.y), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=10.5, fontweight=700, color=INK, zorder=8)
    hl = {(round(h["actual_x"], 2), round(h["actual_y"], 2)) for h in highlights}
    for r in snap.itertuples():
        if (round(r.x, 2), round(r.y, 2)) in hl:
            continue
        if r.is_att:
            _player(ax, r.x, r.y, DARK, getattr(r, "number", None), BG)
        else:
            _player(ax, r.x, r.y, DOT, getattr(r, "number", None), INK, edge=MUTED)
    ax.scatter([cx], [cy], s=640, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=6)
    if carrier_yaw is not None and np.isfinite(carrier_yaw):
        ax.annotate("", (cx + 4.5 * np.cos(carrier_yaw), cy + 4.5 * np.sin(carrier_yaw)),
                    (cx, cy), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=9),
                    zorder=7)
    if ball0 is not None:
        bx, by = ball0
        ax.scatter([bx], [by], s=40, color=INK, zorder=9)
        ax.annotate("ball 1 s earlier", (bx, by), xytext=(7, -11), textcoords="offset points",
                    fontsize=9.5, color=INK2, zorder=9)
    for h in highlights:
        ax_, ay_, gx, gy = h["actual_x"], h["actual_y"], h["ghost_x"], h["ghost_y"]
        if h.get("yaw") is not None and np.isfinite(h["yaw"]):
            th = np.degrees(h["yaw"])
            ax.add_patch(Wedge((ax_, ay_), 8, th - fov_deg, th + fov_deg, facecolor=GREEN,
                               alpha=0.10, edgecolor="none", zorder=1))
            ax.add_patch(Wedge((ax_, ay_), 8, th - fov_deg, th + fov_deg, facecolor="none",
                               edgecolor=GREEN, alpha=0.6, linewidth=0.9,
                               linestyle=(0, (3, 3)), zorder=1))
        ax.scatter([gx], [gy], s=320, facecolor=BG, edgecolor=GREEN, linewidth=2,
                   linestyle=(0, (2, 1.5)), zorder=6)
        ax.annotate("", (gx, gy), (ax_, ay_), arrowprops=dict(arrowstyle="-|>", color=GREEN,
                                                             lw=2, shrinkA=10, shrinkB=9),
                    zorder=7)
        _player(ax, ax_, ay_, GREEN, h.get("number"), BG, z=7)
    if window:
        ax.set_xlim(*window[:2])
        ax.set_ylim(*window[2:])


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


def _legend_pitch(fig, y=0.075, ncol=6, blind: bool = False):
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker="o", ls="", color=DARK, mec=BG, ms=10, label="attackers"),
         Line2D([], [], marker="o", ls="", color=DOT, mec=MUTED, ms=10, label="defenders"),
         Line2D([], [], marker="o", ls="", color=GREEN, mec=BG, ms=10,
                label="defender evaluated"),
         Line2D([], [], marker="o", ls="", mfc=BG, mec=GREEN, ms=10, mew=1.8,
                label="ghost: best spot reachable in 1 s"),
         Line2D([], [], color=DARK, lw=4, alpha=0.5,
                label="possible pass · % = probability it is the next action"),
         Line2D([], [], color=GREEN, lw=7, alpha=0.2,
                label="field of view 1 s earlier (head direction)")]
    if blind:
        from matplotlib.patches import Patch

        h.append(Patch(facecolor="#1a1a1a", alpha=0.42, label="3D: blind spot (dark)"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               frameon=False, fontsize=12.5, labelcolor=INK, handletextpad=0.6,
               columnspacing=2.2)


HERO_SIZE = (17.6, 9.9)  # 16:9, larger canvas so players are not crowded
HERO_SIZE_3D = (17.6, 13.2)  # with the row of 3D views underneath
HERO_BOTTOM = 0.2
HERO_PANEL_ASPECT = 1.4  # pitch window width / height, matches the panel shape


def plot_hero(path, bold: str, regular: str, tags, panels: list[dict], note: str = ""):
    """Side-by-side frames; panel dict: frame (draw_frame kwargs), title, caption. Optional
    view (view3d.draw_view kwargs), view_title and view_labels {player_id or 'ball': text} add a
    row of 3D 'what they could see' scenes underneath."""
    import matplotlib.pyplot as plt

    from . import view3d

    with_views = all("view" in p for p in panels)
    with plt.rc_context(rc()):
        fig = _new(HERO_SIZE_3D if with_views else HERO_SIZE)
        top = header(fig, bold, regular, tags)
        n = len(panels)
        gap, left = 0.05, 0.045
        w = (0.91 - gap * (n - 1)) / n
        bottom = 0.43 if with_views else HERO_BOTTOM
        for i, pnl in enumerate(panels):
            x = left + i * (w + gap)
            ax = fig.add_axes([x, bottom, w, top - bottom - 0.11])
            draw_frame(ax, **pnl["frame"])
            ax.annotate(pnl["title"], (0, 1), xycoords="axes fraction", xytext=(0, 52),
                        textcoords="offset points", fontsize=20, fontweight=800,
                        fontstyle="italic", color=INK, va="bottom")
            ax.annotate(pnl["caption"], (0, 1), xycoords="axes fraction", xytext=(0, 6),
                        textcoords="offset points", fontsize=13, color=INK2, va="bottom",
                        linespacing=1.4)
            if not with_views:
                continue
            vx = fig.add_axes([x, 0.14, w, 0.23])
            _, anchors = view3d.draw_view(vx, **pnl["view"], camera="ball")
            vx.text(-vx.get_xlim()[1], 1.06, pnl["view_title"], fontsize=15, fontweight=800,
                    fontstyle="italic", color=INK, va="bottom")
            for k, (key, txt) in enumerate(pnl.get("view_labels", {}).items()):
                if key not in anchors:
                    continue
                px, py = anchors[key]
                tx = float(np.clip(px + (0.5 if px < 0 else -0.5), -2.2, 2.2))
                vx.annotate(txt, (px, py), xytext=(tx, 0.78 - 0.2 * k), ha="center",
                            va="bottom", fontsize=12, fontweight=700, color=INK, zorder=600,
                            arrowprops=dict(arrowstyle="-", color=INK, lw=1.1),
                            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="none", alpha=0.85))
        _legend_pitch(fig, y=0.072 if with_views else 0.085, ncol=4 if with_views else 3,
                      blind=with_views)
        footer(fig, note)
        _save(fig, path)


# --------------------------------------------------------------------------- charts

def lead_curve(ax, metrics: pd.DataFrame, series: dict[str, tuple[str, str]],
               min_lead: float = 0.0):
    for model, (label, colour) in series.items():
        g = metrics[(metrics.model == model) & (metrics.lead_s >= min_lead)].sort_values("lead_s")
        x = -g.lead_s.to_numpy()
        ax.fill_between(x, g.top1_lo * 100, g.top1_hi * 100, color=colour, alpha=0.14,
                        linewidth=0)
        ax.plot(x, g.top1 * 100, color=colour, linewidth=2.6)
        ax.scatter(x, g.top1 * 100, s=46, color=colour, edgecolor=BG, linewidth=1.5, zorder=4)
        ax.annotate(label, (x[0], g.top1.iloc[0] * 100), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=12.5, fontweight=700,
                    color=INK)
    _axes(ax)
    ax.axvspan(-0.8, -0.3, color=GREEN, alpha=0.06, linewidth=0)
    ax.text(-0.55, 29.5, "defender can\nstill react", ha="center", va="bottom", fontsize=10,
            color=INK2)
    ax.set_xlim(-2.1, 0.85)
    ax.set_xticks([-2, -1.5, -1, -0.5, 0])
    ax.set_ylim(28, 68)


def team_share(ax, teams: pd.DataFrame, league: float | None = None):
    t = teams.sort_values("recoverable_share")
    y = np.arange(len(t))
    ax.hlines(y, t.share_lo * 100, t.share_hi * 100, color=DOT, linewidth=3)
    top = (t.recoverable_share.rank(ascending=False) <= 3).to_numpy()
    ax.scatter(t.recoverable_share * 100, y, s=110, color=np.where(top, GREEN, "#bdbdbd"),
               edgecolor=BG, linewidth=1.6, zorder=3)
    ax.set_yticks(y, [f"{n}  ({m})" for n, m in zip(t.team, t.matches, strict=True)])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=11)
    if league is not None:
        _avg_line(ax, league * 100, "x", f"League {league:.1%}")
    _axes(ax, grid="x")
    ax.set_ylim(-0.7, len(t) - 0.3)


def plot_results(metrics: pd.DataFrame, teams: pd.DataFrame | None, path,
                 league: float | None = None):
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, "Reading", "the Pass, Paying for Position",
                     ("A-League 2024/25", "A: 2 pose matches, held out",
                      "B: 20 matches, (n) = matches"))
        if teams is None:
            ax1 = fig.add_axes([0.08, 0.16, 0.78, top - 0.25])
        else:
            ax1 = fig.add_axes([0.075, 0.16, 0.37, top - 0.25])
            ax2 = fig.add_axes([0.63, 0.16, 0.33, top - 0.25])
        lead_curve(ax1, metrics, {"pose": ("Tracking + body pose", GREEN),
                                  "base": ("Tracking only", DARK)})
        ax1.text(0, 1.04, "A · Body pose reads the pass earlier", transform=ax1.transAxes,
                 fontsize=15, fontweight=800, fontstyle="italic", va="bottom")
        axis_title(ax1, "x", "Time Before Release", "seconds")
        axis_title(ax1, "y", "Next Action Predicted", "top-1 %")
        if teams is not None:
            team_share(ax2, teams, league)
            ax2.text(-0.45, 1.04, "B · Threat lost to positioning", transform=ax2.transAxes,
                     fontsize=15, fontweight=800, fontstyle="italic", va="bottom")
            axis_title(ax2, "x", "Recoverable Threat", "% of threat faced")
        footer(fig, "Bands and bars: 90% bootstrap intervals.")
        _save(fig, path)


def plot_defender_scatter(path, d: pd.DataFrame, bold: str, regular: str, tags, note: str,
                          n_label: int = 8):
    """d: name, sub, x (expected PVL P90), y (value saved vs expected P90); top-y in green."""
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, bold, regular, tags)
        ax = fig.add_axes([0.085, 0.17, 0.875, top - 0.23])
        hi = d.nlargest(n_label, "y").index
        rest = d.drop(hi)
        ax.scatter(rest.x, rest.y, s=150, color=DOT, edgecolor=BG, linewidth=1.2, alpha=0.9,
                   zorder=2)
        ax.scatter(d.loc[hi, "x"], d.loc[hi, "y"], s=230, color=GREEN, edgecolor=BG,
                   linewidth=1.4, zorder=4)
        _avg_line(ax, d.x.mean(), "x")
        _avg_line(ax, d.y.mean(), "y")
        _axes(ax)
        pad_x = (d.x.max() - d.x.min()) * 0.08
        pad_y = (d.y.max() - d.y.min()) * 0.14
        ax.set_xlim(d.x.min() - pad_x, d.x.max() + pad_x)
        ax.set_ylim(d.y.min() - pad_y, d.y.max() + pad_y * 1.6)
        _place_labels(ax, d.loc[hi].sort_values("y", ascending=False))
        axis_title(ax, "x", "Situations Faced: Expected PVL", "P90 mxG")
        axis_title(ax, "y", "Value Saved vs Expected", "P90 mxG")
        footer(fig, note)
        _save(fig, path)


def _place_labels(ax, pts: pd.DataFrame):
    """Name (bold) over a grey sub-label next to each point. Tries slots around the point and
    keeps the one overlapping least with labels already placed (zero if any slot is free)."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox

    taken = []
    dots = [Bbox.from_extents(x - 9, y - 9, x + 9, y + 9)  # other dots are obstacles
            for x, y in ax.transData.transform(pts[["x", "y"]].to_numpy(float))]
    slots = [((0, 22), (0, 10), "center"), ((0, -18), (0, -30), "center"),
             ((12, 6), (12, -6), "left"), ((-12, 6), (-12, -6), "right"),
             ((0, 44), (0, 32), "center"), ((0, -40), (0, -52), "center"),
             ((26, 22), (26, 10), "left"), ((-26, 22), (-26, 10), "right"),
             ((26, -18), (26, -30), "left"), ((-26, -18), (-26, -30), "right")]

    def overlap(a, b):
        w = min(a.x1, b.x1) - max(a.x0, b.x0)
        h = min(a.y1, b.y1) - max(a.y0, b.y0)
        return max(w, 0) * max(h, 0)

    for k_pt, r in enumerate(pts.itertuples()):
        obst = taken + [b for j, b in enumerate(dots) if j != k_pt]
        best = None
        for o1, o2, ha in slots:
            far = abs(o1[0]) > 20 or abs(o1[1]) > 30
            lead = dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=0, shrinkB=7) if far else None
            t1 = ax.annotate(r.name, (r.x, r.y), xytext=o1, textcoords="offset points", ha=ha,
                             va="center", fontsize=11, fontweight=800, color=INK, zorder=6,
                             arrowprops=lead)
            t2 = ax.annotate(r.sub, (r.x, r.y), xytext=o2, textcoords="offset points", ha=ha,
                             va="center", fontsize=9.5, color=INK2, zorder=6)
            for t in (t1, t2):
                t.update_positions(rend)
            b = [t.get_window_extent(rend).expanded(1.04, 1.1) for t in (t1, t2)]
            cost = sum(overlap(x, y) for x in b for y in obst)
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                    best[2].remove()
                best = (cost, t1, t2, b)
            else:
                t1.remove()
                t2.remove()
            if cost == 0:
                break
        taken += best[3]


def plot_bars(path, s: pd.Series, bold: str, regular: str, tags, xlabel: tuple[str, str],
              note: str = "", avg: float | None = None, avg_label: str = "Sample Avg",
              n_green: int = 1, fmt: str = "{:.1f}%"):
    """Horizontal bars, sorted, top `n_green` in green and the rest grey, values at bar ends."""
    import matplotlib.pyplot as plt

    s = s.sort_values()
    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, bold, regular, tags)
        ax = fig.add_axes([0.25, 0.17, 0.69, top - 0.23])
        cols = [GREEN if i >= len(s) - n_green else "#c4c4c4" for i in range(len(s))]
        ax.barh(s.index, s.values, color=cols, height=0.62)
        for i, v in enumerate(s.values):
            ax.text(v + s.max() * 0.012, i, fmt.format(v), va="center", fontsize=12,
                    fontweight=700, color=INK)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=12.5)
        if avg is not None:
            _avg_line(ax, avg, "x", avg_label)
        _axes(ax, grid="x")
        ax.set_xlim(0, s.max() * 1.15)
        axis_title(ax, "x", *xlabel)
        footer(fig, note)
        _save(fig, path)


def plot_perception(path, velocity: tuple[float, float], pose: tuple[float, float],
                    head_err_median: float, head_err_gt90: float):
    import matplotlib.pyplot as plt

    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, "The Unseen", "Pass Is Rarer Than You Think",
                     ("2 pose matches", "Outfield defenders", "Ball 1 s before the pass"))
        ax = fig.add_axes([0.27, 0.17, 0.67, top - 0.23])
        cats = ["Defender-frames with\nthe ball unseen", "Share of PVL that\nis unseen"]
        y = np.arange(2)
        for k, (vals, lab, col) in enumerate([(velocity, "direction of travel", "#c4c4c4"),
                                               (pose, "body pose (head)", GREEN)]):
            yy = y + (-0.2 if k == 0 else 0.2)
            ax.barh(yy, np.array(vals) * 100, height=0.36, color=col)
            for v, yv in zip(vals, yy, strict=True):
                ax.text(v * 100 + 0.25, yv, f"{v:.1%}", va="center", fontsize=13,
                        fontweight=800, color=INK)
                ax.text(v * 100 + 1.6, yv, lab, va="center", fontsize=11.5, color=INK2)
        ax.set_yticks(y, cats)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=12.5)
        ax.invert_yaxis()
        _axes(ax, grid="x")
        ax.set_xlim(0, 19)
        ax.set_xticks([0, 4, 8, 12, 16])
        axis_title(ax, "x", "Share", "%")
        footer(fig, f"Direction of travel vs head yaw: median {head_err_median:.0f}° apart, "
                    f">90° in {head_err_gt90:.0%} of frames.")
        _save(fig, path)


def plot_team_lines(path, lines: pd.DataFrame):
    import matplotlib.pyplot as plt

    order = [("centre-back", GREEN, BG), ("full-back", DARK, BG), ("midfield", "#9b9b9b", BG),
             ("forward", "#dadada", INK)]
    t = lines.sort_values("centre-back")
    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, "Who Holds", "the Positioning Cost?",
                     ("A-League 2024/25", "20 matches", "Share by defender's line"))
        ax = fig.add_axes([0.2, 0.15, 0.76, top - 0.27])
        left = np.zeros(len(t))
        for c, col, txt in order:
            v = t[c].to_numpy() * 100
            ax.barh(t.team, v, left=left, color=col, height=0.68, edgecolor=BG, linewidth=2,
                    label=c.capitalize())
            for i, (lv, vv) in enumerate(zip(left, v, strict=True)):
                if vv >= 9:
                    ax.text(lv + vv / 2, i, f"{vv:.0f}", ha="center", va="center",
                            fontsize=10.5, color=txt, fontweight=700)
            left += v
        ax.tick_params(axis="y", labelcolor=INK, labelsize=11.5)
        _axes(ax, grid="none")
        ax.set_xlim(0, 100)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False,
                  fontsize=12, labelcolor=INK, handlelength=1.2)
        axis_title(ax, "x", "Share of Recoverable Threat", "%")
        footer(fig, "Line of the defender whose best move removes most threat in each frame.")
        _save(fig, path)


def plot_pitch_grid(path, panels: list[dict], bold: str, regular: str, tags, note: str):
    """Half pitches (vertical, goal at the top), one per panel: heatmap and/or ghost arrows.

    panel: title, and optionally heat (x, y, v, bins) and arrows (DataFrame x, y, dx, dy).
    Coordinates in the attacking frame: the defended goal is at +x.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("g", [BG, "#c9f2c9", GREEN, "#006b00"])
    with plt.rc_context(rc()):
        fig = _new()
        top = header(fig, bold, regular, tags)
        n = len(panels)
        w = 0.9 / n
        for i, pnl in enumerate(panels):
            ax = fig.add_axes([0.05 + i * w, 0.12, w * 0.94, top - 0.2])
            p = _pitch(ax, 105.0, 68.0, vertical=True, half=True)
            if "heat" in pnl:
                hx, hy, hv, bins = pnl["heat"]
                st = p.bin_statistic(hx, hy, values=hv, statistic="mean", bins=bins)
                p.heatmap(st, ax=ax, cmap=cmap, edgecolors=BG, linewidth=0.6, zorder=0,
                          vmin=0, vmax=pnl.get("vmax"))
            if "arrows" in pnl:
                a = pnl["arrows"]
                k = pnl.get("scale", 3.0)
                p.arrows(a.x, a.y, a.x + k * a.dx, a.y + k * a.dy, ax=ax, color=GREEN,
                         width=2.2, headwidth=4, headlength=4, zorder=3)
                p.scatter(a.x, a.y, ax=ax, s=14, color=DARK, zorder=4)
            ax.set_title(pnl["title"], fontsize=15, fontweight=800, fontstyle="italic",
                         color=INK, loc="left", pad=8)
        footer(fig, note)
        _save(fig, path)
