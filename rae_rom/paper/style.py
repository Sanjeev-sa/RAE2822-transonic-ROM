"""One look for every paper figure, and small writers for tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import config  # noqa: E402

OUT = config.ROOT / "publication"
FIG = OUT / "figures"
TAB = OUT / "tables"

CFD = "#222222"
FINAL = "#2a78d6"
ISOMAP = "#eb6834"
KRIG = "#1baf7a"
OLD = "#eb6834"
GREY = "#9a9a9a"
SET_COLOURS = {"base_train": "#2a78d6", "base_test": "#7fb2ea", "tra300": "#eb6834", "sup297": "#1baf7a",
               "validation": "#222222"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


def write_table(df, name, caption=""):
    """CSV for checking, LaTeX (booktabs) for the manuscript."""
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    esc = lambda v: str(v).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$")
    cols = "l" + "r" * (df.shape[1] - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(map(esc, df.columns)) + r" \\", r"\midrule"]
    lines += [" & ".join(map(esc, r)) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("table ", name)


def surface_lines(ax, xy, values, sides, lower_ls=None, **kw):
    """Plot a surface quantity on both surfaces with one legend entry (lower_ls changes the lower line)."""
    up, lo = sides
    ax.plot(xy[up, 0], values[up], **kw)
    kw.pop("label", None)
    if lower_ls:
        kw["ls"] = lower_ls
    ax.plot(xy[lo, 0], values[lo], **kw)
