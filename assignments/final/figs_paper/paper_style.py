"""Print defaults and layout checks for the NeurIPS figures."""

import matplotlib as mpl
from matplotlib.text import Text

NEURIPS_WIDTH = 5.5
BLUE, GREEN, RED, GOLD, PINK, SKY, BLACK, GRAY = (
    "#0072B2",
    "#009E73",
    "#D55E00",
    "#E69F00",
    "#CC79A7",
    "#56B4E9",
    "#222222",
    "#777777",
)
METHOD = dict(
    m2=BLUE,
    slot_exog=GREEN,
    raw_exog=GOLD,
    raw_bneck16=SKY,
    oracle=RED,
    base_cc=BLACK,
    oracle_placebo=GRAY,
    m1=PINK,
)


def apply():
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "figure.figsize": (NEURIPS_WIDTH, 2.7),
            "figure.constrained_layout.use": True,
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
            "axes.linewidth": 0.65,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "ytick.labelsize": 8,
            "xtick.labelsize": 8,
        }
    )


def assert_readable(fig, target_width_in=5.5, min_pt=7.0):
    width = fig.get_figwidth()
    if not 0 < width <= 6.5:
        raise AssertionError(f"Native width {width:g} in exceeds print budget")
    fig.canvas.draw()
    for artist in fig.findobj(Text):
        if artist.get_visible() and artist.get_text().strip():
            size = artist.get_fontsize() * target_width_in / width
            if size < min_pt:
                raise AssertionError(f"{artist.get_text()!r} prints at {size:.2f} pt")
