"""Journal look for the manuscript figures (AIP / Physics of Fluids).

Times-type text and STIX maths, 8 pt at print size, boxed axes with inward ticks,
single column 3.37 in, double column 6.69 in. One colour per model across every figure.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .. import config  # noqa: E402

OUT = config.ROOT / "publication" / "pof"
ONE, TWO = 3.37, 6.69                      # column widths (inches)

for f in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(f))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": False, "legend.handlelength": 1.8, "axes.grid": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# one colour per model (Okabe-Ito, colour-blind safe)
C = {"cfd": "#000000", "ae": "#0072B2", "direct": "#CC79A7", "convex": "#D55E00", "affine": "#E69F00",
     "knn": "#999999", "pod": "#56B4E9", "krig": "#009E73", "local": "#7A7A7A", "exp": "#000000", "wind": "#7F7F7F"}
LABEL = {"ae": "AE + MLP", "direct": "Direct MLP", "convex": "ISOMAP + convex back-map (present)",
         "affine": "ISOMAP + affine back-map (Mufti et al.)", "knn": "ISOMAP + KNN back-map",
         "pod": "POD + MLP", "krig": "POD + Kriging", "local": "Regime-local POD + Kriging"}
SETS = {"base_train": ("Base, train", "#0072B2"), "base_test": ("Base, test", "#56B4E9"),
        "tra300": ("Transonic-$Re$", "#D55E00"), "sup297": ("Supersonic, fixed $Re$", "#009E73"),
        "validation": ("RAE2822 Case 9", "#000000")}


def panel(ax, letter, x=-0.02, y=1.02, **kw):
    kw = {"ha": "right", "va": "bottom", "fontsize": 8.5, **kw}
    ax.text(x, y, f"({letter})", transform=ax.transAxes, **kw)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("figure", name)
    return OUT / f"{name}.png"


def surface(ax, xy, values, sides, **kw):
    """upper and lower surface as two lines with one legend entry"""
    up, lo = sides
    ax.plot(xy[up, 0], values[up], **kw)
    kw.pop("label", None)
    ax.plot(xy[lo, 0], values[lo], **kw)
