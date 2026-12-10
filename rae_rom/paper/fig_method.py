"""Method figures: ROM pipeline, network architecture, latent spaces and back-map weights, algorithm boxes."""
import subprocess

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from .. import config, data
from ..embed import Stacker, IsomapEmbedding, PODEmbedding
from ..backmap import ConvexBackmap
from ..backmap_mufti import mufti_weights
from .pof import C, ONE, TWO, OUT, panel, save, surface


def _box(ax, x, y, w, h, text, fc="white", ec="#333333", fs=6.8, lw=0.7):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.01",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25)


def _arr(ax, a, b, ls="-", col="#333333"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color=col, ls=ls,
                                                    shrinkA=0, shrinkB=0, mutation_scale=7))


def fig_rom_pipeline():
    """offline (training) and online (prediction) stages of the three latent routes and the direct baseline"""
    fig, ax = plt.subplots(figsize=(TWO, 2.7))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.53), 1, 0.46, fc="#f2f6fb", ec="none"))
    ax.add_patch(Rectangle((0.0, 0.0), 1, 0.5, fc="#f6f6f2", ec="none"))
    ax.text(0.008, 0.975, "offline (once)", fontsize=7.5, style="italic", va="top")
    ax.text(0.008, 0.485, "online (per query, < 1 ms)", fontsize=7.5, style="italic", va="top")
    y1, y2 = 0.75, 0.25
    _box(ax, 0.085, y1, 0.15, 0.2, "CFD snapshots\n$Y=[C_p\\,|\\,C_f]$\n$640\\times902$")
    for dy, t in ((0.12, "POD (15 modes, 97 % energy)"), (0, "ISOMAP ($k$ = 10, $d$ = 10)"), (-0.12, "autoencoder ($d$ = 10)")):
        _box(ax, 0.34, y1 + dy, 0.26, 0.085, t)
        _arr(ax, (0.16, y1), (0.21, y1 + dy))
        _arr(ax, (0.47, y1 + dy), (0.525, y1))
    _box(ax, 0.60, y1, 0.15, 0.2, "latent codes\n$z_i\\in\\mathbb{R}^{d}$")
    _box(ax, 0.86, y1, 0.24, 0.2, "MLP regression\n$(M_\\infty,\\alpha,Re)\\mapsto z$\n5$\\times$500, ReLU")
    _arr(ax, (0.675, y1), (0.74, y1))
    _box(ax, 0.085, y2, 0.15, 0.16, "new condition\n$(M_\\infty,\\alpha,Re)$")
    _box(ax, 0.26, y2, 0.12, 0.16, "trained MLP\n$\\hat z$")
    for dy, t in ((0.11, "POD: $\\hat Y=\\bar Y+\\Phi\\hat z$"), (0, "AE: decoder$(\\hat z)$"),
                  (-0.11, "ISOMAP: $\\hat Y=\\sum_j w_j Y_j$  (convex | affine)")):
        _box(ax, 0.52, y2 + dy, 0.31, 0.08, t)
        _arr(ax, (0.32, y2), (0.365, y2 + dy))
        _arr(ax, (0.675, y2 + dy), (0.74, y2))
    _box(ax, 0.86, y2, 0.24, 0.18, "$\\hat C_p,\\ \\hat C_f$ (451 nodes)\n$\\rightarrow C_L,\\ C_D,\\ C_M$\nshock position")
    _arr(ax, (0.16, y2), (0.20, y2))
    _arr(ax, (0.86, y1 - 0.1), (0.29, y2 + 0.08), ls="--", col="#888888")
    ax.text(0.80, 0.555, "trained weights", fontsize=6.3, color="#666666", ha="center")
    ax.text(0.5, 0.035, "baseline without a latent space: direct MLP $(M_\\infty,\\alpha,Re)\\mapsto[C_p,C_f]\\in\\mathbb{R}^{902}$",
            fontsize=6.5, color="#555555", ha="center")
    return save(fig, "fig11_rom_pipeline")


def fig_architecture():
    """autoencoder and regression network, layer by layer"""
    fig, ax = plt.subplots(figsize=(TWO, 2.5))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    enc = [902, 512, 256, 64, 10]
    layers = enc + enc[-2::-1]
    xs = np.linspace(0.05, 0.95, len(layers))
    hmax = 0.5
    yc = 0.68
    h = lambda n: 0.05 + hmax * np.log(n) / np.log(902)
    for k, (x, n) in enumerate(zip(xs, layers)):
        col = "#0072B2" if k < 4 else ("#D55E00" if k == 4 else "#56B4E9")
        ax.add_patch(Rectangle((x - 0.018, yc - h(n) / 2), 0.036, h(n), fc=col, ec="k", lw=0.5, alpha=0.9))
        ax.text(x, yc - h(n) / 2 - 0.035, f"{n}", ha="center", va="top", fontsize=6.5)
        if k:
            xp, npv = xs[k - 1], layers[k - 1]
            ax.fill([xp + 0.018, x - 0.018, x - 0.018, xp + 0.018],
                    [yc + h(npv) / 2, yc + h(n) / 2, yc - h(n) / 2, yc - h(npv) / 2], color="#cfd8e3", lw=0, zorder=0)
    ax.text(np.mean(xs[:4]), yc + 0.33, "encoder (ReLU)", ha="center", fontsize=7.5)
    ax.text(np.mean(xs[5:]), yc + 0.33, "decoder (ReLU)", ha="center", fontsize=7.5)
    ax.text(xs[4], yc + 0.15, "$z\\in\\mathbb{R}^{10}$\n(linear)", ha="center", fontsize=6.8)
    ax.text(xs[0], yc + 0.33, "$[C_p,C_f]$", ha="center", fontsize=7)
    ax.text(xs[-1], yc + 0.33, "$[\\hat C_p,\\hat C_f]$", ha="center", fontsize=7)
    # regression network feeding the bottleneck
    ym = 0.14
    mx = np.linspace(0.18, 0.40, 7)
    for k, (x, n) in enumerate(zip(mx, [3, 500, 500, 500, 500, 500, 10])):
        hh = 0.04 + 0.13 * np.log(n) / np.log(500)
        ax.add_patch(Rectangle((x - 0.012, ym - hh / 2), 0.024, hh, fc="#009E73" if 0 < k < 6 else "#7f7f7f",
                               ec="k", lw=0.5))
        ax.text(x, ym - hh / 2 - 0.025, f"{n}", ha="center", va="top", fontsize=6)
    ax.text(mx[0] - 0.03, ym, "$(M_\\infty,\\alpha,Re)$", ha="right", va="center", fontsize=7)
    ax.text(np.mean(mx), ym + 0.13, "regression MLP, 5$\\times$500, ReLU", ha="center", fontsize=7)
    _arr(ax, (mx[-1] + 0.015, ym), (xs[4] - 0.02, yc - h(10) / 2 - 0.06))
    ax.text(0.62, ym + 0.02, "training: Adam, lr $10^{-3}$, cosine decay, batch 32,\n3000 epochs, weight decay $10^{-6}$;"
            " inputs and codes standardised", fontsize=6.5, va="center")
    return save(fig, "fig12_architecture")


def _train_latent():
    train, test = data.re_varied_pool()
    st = Stacker().fit(train.cp, train.cf)
    return train, test, st, st.join(train.cp, train.cf), st.join(test.cp, test.cf)


def fig_latent():
    """(a) POD energy, (b) ISOMAP coordinates, (c) back-map weights, (d) blended Cf near the shock"""
    train, test, st, Y, Yt = _train_latent()
    pod = PODEmbedding(modes=60).fit(Y)
    _, s, _ = np.linalg.svd(Y - Y.mean(0), full_matrices=False)
    e = np.cumsum(s ** 2) / (s ** 2).sum()
    iso = IsomapEmbedding().fit(Y)
    zt = iso.transform(Yt)
    fig, ax = plt.subplots(2, 2, figsize=(TWO, 4.3))
    a = ax[0, 0]
    a.plot(np.arange(1, 61), 100 * (1 - e[:60]), "o-", ms=2, color=C["pod"], lw=0.8)
    a.axvline(15, color="k", lw=0.5, ls=":")
    a.text(16, 30, f"15 modes: {100 * e[14]:.1f} % energy", fontsize=6.5)
    a.set(yscale="log", xlabel="number of POD modes", ylabel="unresolved energy (%)")
    a = ax[0, 1]
    sc = a.scatter(iso.z[:, 0], iso.z[:, 1], c=train.X[:, 0], s=3, lw=0, cmap="viridis", vmin=0.6, vmax=1.2)
    cb = fig.colorbar(sc, ax=a, pad=0.02, aspect=25)
    cb.set_label("$M_\\infty$")
    a.set(xlabel="ISOMAP coordinate 1", ylabel="ISOMAP coordinate 2")
    # illustrative test case: transonic, where the affine blend leaves the data
    up, lo = data.surface_sides()
    xy = data.surface_xy()
    best, k = None, 10
    for i in np.where((test.X[:, 0] > 0.8) & (test.X[:, 0] < 0.95))[0]:
        d = np.linalg.norm(iso.z - zt[i], axis=1)
        nb = np.argsort(d)[:k]
        wa = mufti_weights(zt[i], iso.z[nb])
        wc = ConvexBackmap(k=k).weights(zt[i], iso.z[nb])
        cfa = st.split((wa @ Y[nb])[None])[1][0]
        score = (cfa < 0).sum() + 10 * (wa.min() < -0.2)
        if best is None or score > best[0]:
            best = (score, i, nb, wa, wc)
    _, i, nb, wa, wc = best
    a = ax[1, 0]
    j = np.arange(k)
    a.bar(j - 0.2, wa, 0.38, color=C["affine"], label="affine (Mufti et al.)")
    a.bar(j + 0.2, wc, 0.38, color=C["convex"], label="convex (present)")
    a.axhline(0, color="k", lw=0.5)
    a.set(xlabel="neighbour $j$ (nearest first)", ylabel="weight $w_j$", xticks=j)
    a.legend(fontsize=6)
    a = ax[1, 1]
    cfa, cfc = st.split((wa @ Y[nb])[None])[1][0], st.split((wc @ Y[nb])[None])[1][0]
    for n in nb:
        a.plot(xy[up, 0], 1e3 * train.cf[n][up], color="0.82", lw=0.5)
    a.plot(xy[up, 0], 1e3 * test.cf[i][up], color="k", lw=1.1, label="CFD")
    a.plot(xy[up, 0], 1e3 * cfa[up], color=C["affine"], lw=1.0, ls="--", label="affine blend")
    a.plot(xy[up, 0], 1e3 * cfc[up], color=C["convex"], lw=1.0, label="convex blend")
    a.axhline(0, color="k", lw=0.4, ls=":")
    a.set(xlabel="$x/c$", ylabel="upper-surface $C_f\\times10^3$",
          title=f"$M_\\infty$ = {test.X[i, 0]:.3f}, $\\alpha$ = {test.X[i, 1]:.2f}$^\\circ$ (neighbours in grey)")
    a.legend(fontsize=6, loc="upper right")
    for q, a in enumerate(ax.flat):
        panel(a, "abcd"[q])
    fig.subplots_adjust(hspace=0.45, wspace=0.38)
    return save(fig, "fig13_latent")


ALGO = r"""\documentclass{article}
\usepackage[paperwidth=17cm,paperheight=12cm,margin=0.5cm]{geometry}\pagestyle{empty}
\usepackage{mathptmx}\usepackage{amsmath,amssymb}\usepackage{algorithm}\usepackage{algpseudocode}
\begin{document}
\begin{algorithm}[H]
\caption{Latent ROM with the convex back-map (ISOMAP route)}
\begin{algorithmic}[1]
\Require training snapshots $\{(\mu_i, Y_i)\}_{i=1}^{N}$, $\mu=(M_\infty,\alpha,Re)$, $Y=[C_p/\sigma_p,\ C_f/\sigma_f]\in\mathbb{R}^{902}$
\Statex \textbf{Offline}
\State $z_i \gets \mathrm{ISOMAP}_{k=10,\,d=10}(Y_i)$, \quad $i=1,\dots,N$
\State fit $f_\theta:\mu\mapsto z$ (MLP $5\times500$, ReLU) by minimising $\sum_i \|f_\theta(\mu_i)-z_i\|^2$
\State choose the neighbour count $k_b$ by five-fold cross-validation on the training set only
\Statex \textbf{Online}, for a new $\mu^\ast$
\State $\hat z \gets f_\theta(\mu^\ast)$
\State $\mathcal{N} \gets$ indices of the $k_b$ training codes nearest to $\hat z$; \quad $c_j \gets (\|\hat z-z_j\|/\max_l\|\hat z-z_l\|)^{\gamma}$
\State $w \gets \arg\min_{w}\ \big\|\hat z-\sum_{j\in\mathcal N} w_j z_j\big\|^2+\varepsilon\sum_{j} c_j w_j^2$ \quad s.t. $w_j\ge 0,\ \sum_j w_j=1$ \Comment{NNLS}
\State $\hat Y \gets \sum_{j\in\mathcal N} w_j Y_j$ \Comment{inside the convex hull of real solutions}
\State $\hat C_p,\hat C_f \gets$ unscale$(\hat Y)$; \quad $C_L, C_D, C_M \gets$ surface integration of $\hat C_p$ and $\hat C_f$
\end{algorithmic}
\end{algorithm}
\end{document}
"""


def fig_algorithm():
    d = OUT / "algo"
    d.mkdir(parents=True, exist_ok=True)
    (d / "algorithm1.tex").write_text(ALGO)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "algorithm1.tex"], cwd=d, capture_output=True)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "algorithm1.pdf", str(OUT / "alg01_convex")], cwd=d)
    from PIL import Image, ImageOps
    im = Image.open(OUT / "alg01_convex.png").convert("RGB")
    box = ImageOps.invert(im).getbbox()
    im.crop((box[0] - 20, box[1] - 20, box[2] + 20, box[3] + 20)).save(OUT / "alg01_convex.png")
    print("figure alg01_convex")
    return OUT / "alg01_convex.png"


def build():
    return [fig_rom_pipeline(), fig_architecture(), fig_latent(), fig_algorithm()]
