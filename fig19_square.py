"""Fig. 19 with square parity panels: y = x at 45 degrees, same ticks on both axes.

usage (from the repository root): python fig19_square.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rae_rom.paper.fig_results import _test, preds, _shocks, C, LABEL

MODELS = (("krig", "^"), ("direct", "D"), ("ae", "o"), ("affine", "v"), ("convex", "s"))


def square(ax, lo, hi, step):
    ax.plot([lo, hi], [lo, hi], "k-", lw=0.6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = np.arange(lo, hi + 1e-9, step)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal", adjustable="box")


def main():
    test = _test()
    P = preds(test)
    M = test.X[:, 0]
    has, xs, jump = _shocks(test.cp, M)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4))
    for m, mk in MODELS:
        h, x, j = _shocks(P[m][0], M)
        ok = has & h
        name = LABEL[m].split(" (")[0]
        ax[0].plot(xs[ok], x[ok], mk, ms=3, mfc="none", mew=0.6, color=C[m],
                   label=f"{name}: {ok.sum()}/{has.sum()}")
        ax[1].plot(jump[ok], j[ok], mk, ms=3, mfc="none", mew=0.6, color=C[m])

    square(ax[0], 0.1, 0.8, 0.1)
    square(ax[1], 0.0, 1.6, 0.4)
    ax[0].set(xlabel="CFD shock position $x_s/c$", ylabel="ROM $x_s/c$")
    ax[1].set(xlabel=r"CFD pressure jump $\Delta C_p$", ylabel=r"ROM $\Delta C_p$")
    ax[0].legend(fontsize=6, loc="lower right", title="shocks found", title_fontsize=6)
    ax[0].text(0.02, 0.96, "(a)", transform=ax[0].transAxes, va="top")
    ax[1].text(0.02, 0.96, "(b)", transform=ax[1].transAxes, va="top")
    fig.tight_layout(w_pad=2.0)
    fig.savefig("fig19_shock_square.pdf")
    fig.savefig("fig19_shock_square.png", dpi=300)
    print("saved fig19_shock_square.png / .pdf")


if __name__ == "__main__":
    main()
