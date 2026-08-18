"""
Shared plotting style so every figure in the project reads as one system.

Design decisions worth knowing when you study this later
--------------------------------------------------------
1. COLOUR IS ASSIGNED BY JOB, NOT BY TASTE.
   - sequential (one hue, light->dark) for *magnitude* comparisons
   - categorical (fixed hue order, never cycled) only when the series
     themselves are the subject
   - emphasis (one accent + grey) when a single series is the story
2. The categorical order below is colour-vision-deficiency safe: it was checked
   with a palette validator rather than eyeballed. The 4-slot adjacent order
   clears a worst-case CVD separation of dE 9.1 and normal-vision dE 22.9; the
   first 3 slots also clear the stricter all-pairs gate used for scatter plots.
3. Several accent hues sit below 3:1 contrast on a near-white surface, so any
   chart using them also carries visible value labels or a printed table --
   colour never carries meaning on its own.
4. Gridlines are hairline, solid and recessive; the data is the only loud thing.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Palette (validated; do not reorder casually -- the ORDER is the CVD safeguard)
# --------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed categorical order. Take slots from the front; never generate a 9th hue.
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

ACCENT = CATEGORICAL[0]          # the emphasis hue
DEEMPHASIS = "#c3c2b7"           # everything that is context, not story

# Single-hue blue ramp for magnitude encoding (light -> dark).
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"]
# Ordinal subset: the light end still clears 2:1 against the surface, so discrete
# ordered marks stay visible (validated with --ordinal).
ORDINAL_4 = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]

# Diverging pair: blue <-> red with a NEUTRAL GREY midpoint. A hue at the
# midpoint would imply "something" where the data means "nothing".
DIVERGING = ("#2a78d6", "#f0efec", "#d03b3b")

# Store types get stable identities across every chart in the project. Colour
# follows the entity, never its rank -- filtering stores must not repaint them.
STORE_TYPE_COLORS = {"A": CATEGORICAL[0], "B": CATEGORICAL[1], "C": CATEGORICAL[2]}

# Holidays likewise keep one identity throughout.
HOLIDAY_COLORS = {
    "Super Bowl": CATEGORICAL[0],
    "Labor Day": CATEGORICAL[2],
    "Thanksgiving": CATEGORICAL[1],
    "Christmas": CATEGORICAL[7],
}


def set_style() -> None:
    """Apply the project-wide matplotlib defaults. Call once per notebook."""
    mpl.rcParams.update(
        {
            # surfaces
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "savefig.dpi": 150,
            "figure.dpi": 110,
            # typography -- one sans everywhere, no display faces
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "text.color": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            # chrome: recessive, hairline, solid (never dashed)
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # marks
            "lines.linewidth": 2.0,          # 2px lines
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 5,           # >= 8px diameter
            "patch.linewidth": 0,            # no borders on bars; gaps do the separating
            # legend: always present for >=2 series, but visually quiet
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_SECONDARY,
            "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        }
    )


def thousands(ax, axis: str = "y", currency: str = "$") -> None:
    """Comma-group axis ticks and compact them to K/M. Keeps ticks readable."""

    def fmt(v, _pos):
        sign = "-" if v < 0 else ""
        v = abs(v)
        if v >= 1_000_000:
            return f"{sign}{currency}{v / 1_000_000:,.1f}M"
        if v >= 1_000:
            return f"{sign}{currency}{v / 1_000:,.0f}K"
        return f"{sign}{currency}{v:,.0f}"

    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(mpl.ticker.FuncFormatter(fmt))


def label_bars(ax, bars, values, fmt="{:,.0f}", pad=3, horizontal=False) -> None:
    """
    Direct-label bar tips.

    Two reasons this exists: (a) labels beat gridlines for precision, and (b)
    the lighter accents in this palette are below 3:1 contrast, so a visible
    label is *required* relief -- colour must never be the only channel.
    Text wears an ink token, never the series colour.
    """
    for bar, val in zip(bars, values):
        if horizontal:
            end = bar.get_width()
            # A negative bar grows left, so its free end is on the left: flip the
            # anchor and the offset, or the label lands *inside* the bar.
            neg = end < 0
            x, y = end, bar.get_y() + bar.get_height() / 2
            ha, va = ("right" if neg else "left"), "center"
            offset = (-pad if neg else pad, 0)
        else:
            end = bar.get_height()
            neg = end < 0
            x, y = bar.get_x() + bar.get_width() / 2, end
            ha, va = "center", ("top" if neg else "bottom")
            offset = (0, -pad if neg else pad)
        ax.annotate(
            fmt.format(val),
            (x, y),
            textcoords="offset points",
            xytext=offset,
            ha=ha,
            va=va,
            fontsize=8.5,
            color=INK_SECONDARY,
        )


def style_correlogram(ax, values=None) -> None:
    """
    Restyle a statsmodels plot_acf/plot_pacf axis to the project palette.

    The subtlety worth remembering: statsmodels draws the confidence band with
    `fill_between` (a PolyCollection) and the stems with `vlines` (a
    LineCollection) -- both live in `ax.collections`. Recolouring every
    collection indiscriminately makes the CI band *and the stems* grey-and-
    transparent, which silently erases the stems and leaves a bare dot plot.
    So filter by collection type.

    Passing `values` tightens the y-limits to the data. statsmodels defaults to
    the full [-1, 1], which for real weekly retail data (max |rho| ~ 0.5) wastes
    over half the panel height and visually flattens the structure.
    """
    from matplotlib.collections import LineCollection, PolyCollection

    for coll in ax.collections:
        if isinstance(coll, PolyCollection):        # the CI band -> recessive
            coll.set_facecolor(DEEMPHASIS)
            coll.set_alpha(0.30)
            coll.set_edgecolor("none")
        elif isinstance(coll, LineCollection):      # the stems -> keep them visible
            coll.set_color(ACCENT)
            coll.set_linewidth(1.4)

    for line in ax.lines:
        line.set_color(ACCENT)
        line.set_markerfacecolor(ACCENT)
        line.set_markeredgecolor(SURFACE)   # 2px surface ring keeps overlaps legible
        line.set_markeredgewidth(1.2)
        line.set_markersize(5)

    ax.axhline(0, color=AXIS, lw=0.9, zorder=1)

    if values is not None:
        import numpy as np

        m = float(np.nanmax(np.abs(np.asarray(values, dtype=float)[1:])))
        pad = max(0.12, m * 0.35)
        ax.set_ylim(-m - pad, m + pad)


def despine_all(ax) -> None:
    """Drop every spine -- for panels where the gridline is enough."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def save(fig, name: str) -> None:
    """Persist a figure to outputs/figures with a consistent name and dpi."""
    from src.config import FIGURE_DIR

    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    print(f"saved -> {path.relative_to(FIGURE_DIR.parents[1])}")
