"""Problem set-up figures: framework overview, domain, mesh, sampling of the parameter space."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, Circle

from .. import config
from .pof import C, SETS, ONE, TWO, panel, save

MESH = config.ROOT / "cfd" / "mesh" / "rae2822_fine.su2"


def read_su2(path=MESH):
    """-> points (n, 2), list of cells (node index lists), marker -> boundary edges"""
    lines = open(path).read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("NELEM"))
    ne = int(lines[i].split("=")[1])
    cells = [list(map(int, l.split()[1:-1])) for l in lines[i + 1:i + 1 + ne]]
    j = next(k for k, l in enumerate(lines) if l.startswith("NPOIN"))
    npo = int(lines[j].split("=")[1].split()[0])
    pts = np.array([list(map(float, l.split()[:2])) for l in lines[j + 1:j + 1 + npo]])
    return pts, cells


def _box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", linespacing=1.25)


def _arrow(ax, a, b, **kw):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333",
                                                    shrinkA=0, shrinkB=0, mutation_scale=7, **kw))


def fig_framework():
    """Fig. 1: database generation, verification and validation, ROM training and evaluation."""
    fig, ax = plt.subplots(figsize=(TWO, 2.55))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    cols = [(0.165, "I. RANS database", "#e8f1fa"), (0.5, "II. Verification and validation", "#fdf0e6"),
            (0.835, "III. Reduced-order models", "#e9f6f1")]
    for x, t, fc in cols:
        ax.add_patch(FancyBboxPatch((x - 0.145, 0.03), 0.29, 0.86, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=fc, ec="none"))
        ax.text(x, 0.93, t, ha="center", va="center", fontsize=8, weight="bold")
    I = ["Sampling of $(M_\\infty,\\alpha,Re)$\n1097 cases, $M_\\infty$ 0.6–1.2",
         "Hybrid mesh, 44 341 points\nfirst cell $2\\times10^{-6}c$ ($y^+<1$)",
         "SU2 RANS–SA\nJST, implicit, Cauchy $10^{-6}$",
         "Surface $C_p$, $C_f$ (451 nodes)\n+ histories, $C_L$, $C_D$, $C_M$"]
    II = ["Iterative convergence\nresiduals, force drift",
          "Wall resolution\n$y^+$ on every case",
          "Grid convergence (GCI)\n3 grids, $r=1.5$; far field 50c/100c",
          "Validation, Case 9\nexperiment + NASA WIND"]
    III = ["Snapshots $[C_p, C_f]\\in\\mathbb{R}^{902}$\n640 train / 160 test",
           "Latent space $z\\in\\mathbb{R}^{10}$\nPOD | ISOMAP | autoencoder",
           "MLP $(M_\\infty,\\alpha,Re)\\rightarrow z$\nback-map: decoder | convex | affine",
           "Evaluation: $C_p$, $C_f$, shocks,\n$C_L$, $C_D$, physical admissibility"]
    ys = [0.76, 0.555, 0.35, 0.145]
    for x, items in zip((0.165, 0.5, 0.835), (I, II, III)):
        for k, (y, t) in enumerate(zip(ys, items)):
            _box(ax, x, y, 0.262, 0.15, t, fs=6.6)
            if k:
                _arrow(ax, (x, ys[k - 1] - 0.075), (x, y + 0.075))
    for xa in (0.3125, 0.6475):
        ax.annotate("", xy=(xa + 0.03, 0.46), xytext=(xa - 0.005, 0.46),
                    arrowprops=dict(arrowstyle="simple,head_width=0.9,head_length=0.6,tail_width=0.35",
                                    fc="#555555", ec="none"))
    return save(fig, "fig01_framework")


def fig_domain():
    """Fig. 2: (a) computational domain and boundary conditions (not to scale), (b) RAE2822 and surface nodes."""
    from .. import data
    xy, (up, lo) = data.surface_xy(), data.surface_sides()
    loop = np.r_[up, lo[::-1]]
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.1), gridspec_kw=dict(width_ratios=[1, 1.9]))
    a = ax[0]
    a.add_patch(Circle((0, 0), 1, fc="#f4f7fb", ec="k", lw=0.8))
    a.fill(0.45 * (xy[loop, 0] - 0.5), 0.45 * xy[loop, 1] * 1.6, color="k", lw=0)
    a.annotate("", xy=(-0.42, 0.1), xytext=(-0.85, -0.05), arrowprops=dict(arrowstyle="-|>", lw=0.9))
    a.text(-0.66, 0.1, "$M_\\infty,\\ \\alpha,\\ Re$", ha="center", va="bottom", fontsize=7)
    a.annotate("", xy=(0.707, 0.707), xytext=(0.2, 0.2), arrowprops=dict(arrowstyle="-|>", lw=0.6))
    a.text(0.36, 0.5, "$R=50c$", fontsize=7, rotation=45, ha="center")
    a.text(0, -0.7, "characteristic\nfar field", ha="center", fontsize=6.5)
    a.text(0, -0.2, "adiabatic no-slip wall", ha="center", fontsize=6.5)
    a.text(0, 1.06, "not to scale", ha="center", fontsize=6, style="italic")
    a.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.12), aspect="equal")
    a.axis("off")
    panel(a, "a", x=0.06, y=0.97)
    b = ax[1]
    b.fill(xy[loop, 0], xy[loop, 1], color="#e9eef5", lw=0)
    b.plot(xy[loop, 0], xy[loop, 1], "-", lw=0.5, color="k")
    b.plot(xy[:, 0], xy[:, 1], "o", ms=0.9, mew=0, color=C["ae"])
    b.set(xlabel="$x/c$", ylabel="$y/c$", aspect="equal", xlim=(-0.03, 1.03), ylim=(-0.075, 0.075))
    panel(b, "b")
    fig.tight_layout(w_pad=1.0)
    return save(fig, "fig02_domain")


def fig_mesh():
    """Fig. 3: production mesh, (a) far field (b) near field (c) leading edge (d) trailing edge."""
    pts, cells = read_su2()
    polys = [pts[c] for c in cells]
    views = [((-76, 76), (-52.4, 52.4), "far field, $R=50c$"), ((-0.35, 1.45), (-0.62, 0.62), "near field"),
             ((-0.012, 0.03), (-0.0145, 0.0145), "leading edge"), ((0.985, 1.007), (-0.0076, 0.0076), "trailing edge")]
    fig, axs = plt.subplots(2, 2, figsize=(TWO, 3.85))
    for k, (a, (xl, yl, t)) in enumerate(zip(axs.flat, views)):
        cx, cy = np.mean(xl), np.mean(yl)
        r = max(xl[1] - xl[0], yl[1] - yl[0])
        keep = [p for p in polys if abs(p[:, 0].mean() - cx) < r and abs(p[:, 1].mean() - cy) < r]
        a.add_collection(PolyCollection(keep, fc="none", ec="#1f1f1f", lw=0.12 if k else 0.08))
        a.set(xlim=xl, ylim=yl, aspect="equal")
        a.set_title(t, fontsize=7.5, pad=3)
        a.tick_params(labelsize=6.5)
        panel(a, "abcd"[k])
    axs[1, 0].set_xlabel("$x/c$"); axs[1, 1].set_xlabel("$x/c$")
    axs[0, 0].set_ylabel("$y/c$"); axs[1, 0].set_ylabel("$y/c$")
    axs[1, 0].text(0.97, 0.05, "first cell $2\\times10^{-6}c$\ngrowth ratio 1.12", fontsize=6.5, ha="right",
                   transform=axs[1, 0].transAxes, bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.5))
    fig.tight_layout()
    return save(fig, "fig03_mesh")


def fig_sampling(cases):
    """Fig. 4: sampled conditions, (a) Mach-AoA (b) Mach-Re (c) AoA-Re."""
    fig, ax = plt.subplots(1, 3, figsize=(TWO, 2.15))
    pairs = (("Mach", "AOA", "$M_\\infty$", "$\\alpha$ (deg)"), ("Mach", "Re", "$M_\\infty$", "$Re\\ (\\times10^6)$"),
             ("AOA", "Re", "$\\alpha$ (deg)", "$Re\\ (\\times10^6)$"))
    for k, (a, (xc, yc, xl, yl)) in enumerate(zip(ax, pairs)):
        for s in ("base_train", "base_test", "tra300", "sup297", "validation"):
            q = cases[cases.set == s]
            lab, col = SETS[s]
            sc = 1e-6 if yc == "Re" else 1
            kw = dict(marker="*", s=55, zorder=5, ec="white", lw=0.3) if s == "validation" else dict(s=2.5, lw=0)
            a.scatter(q[xc], q[yc] * sc, color=col, label=f"{lab} ({len(q)})", **kw)
        a.set(xlabel=xl, ylabel=yl)
        panel(a, "abc"[k])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="*" if s == "validation" else "o", ms=6 if s == "validation" else 3.5,
                color=SETS[s][1]) for s in ("base_train", "base_test", "tra300", "sup297", "validation")]
    l = [t.get_label() for t in ax[0].collections]
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, "fig04_sampling")


def build():
    cases = pd.read_csv(config.DATA / "v2" / "cases.csv")
    return [fig_framework(), fig_domain(), fig_mesh(), fig_sampling(cases)]
