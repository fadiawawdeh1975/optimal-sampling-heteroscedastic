"""Matplotlib settings used for the figures of the paper (plain matplotlib, no other dependency)."""
import matplotlib as mpl
import matplotlib.colors as mcolors

FOCAL = '#C0392B'      # colour of the design the figure is about
GREY = '#6B6B6B'


def apply_style(sizes=(9, 8, 7)):
    """Font-size ladder (titles/labels, legend, ticks), open frame, 400-dpi tight PNG output."""
    base, secondary, tick = sizes
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "lines.linewidth": 1.5,
        "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _luminance(rgb):
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055)**2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def focal_palette(labels, focal, focal_color=FOCAL):
    """Colours for labels: focal_color for the focal labels, desaturated default-cycle colours
    (darkened to at least 3:1 contrast on white) for the others."""
    base = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    focal = {focal} if isinstance(focal, str) else set(focal)

    def mute(c):
        r, g, b = mcolors.to_rgb(c)
        m = (r + g + b) / 3
        rgb = (0.3 * r + 0.7 * m, 0.3 * g + 0.7 * m, 0.3 * b + 0.7 * m)
        shades = (mcolors.to_hex([v * step / 50 for v in rgb]) for step in range(50, -1, -1))
        return next(s for s in shades if _contrast(mcolors.to_rgb(s), (1, 1, 1)) >= 3)

    return [focal_color if l in focal else mute(base[i % len(base)]) for i, l in enumerate(labels)]


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams["font.size"] + 1, va="bottom", ha="left")
