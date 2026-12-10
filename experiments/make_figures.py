"""Figures for the paper from results/. Run after the experiments."""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from _common import show  # noqa: F401,E402

from rae_rom import config, data  # noqa: E402

R = config.RESULTS
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

SHORT = {"KNN (inverse distance, k by CV)": "KNN", "IDW 1/(d+0.1)^4": "IDW", "KRR (RBF)": "KRR",
         "Convex (Eq. 7 with w >= 0)": "Convex", "Mufti (affine, Eq. 6-8)": "Mufti"}


def short(m):
    for k, v in SHORT.items():
        m = m.replace(k, v)
    return m.replace("ISOMAP+MLP | ", "ISOMAP+MLP+").replace("ceiling | ", "ceiling ")


def bars(name, out, title):
    f = R / name / "summary.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    s = s[s.test == s.test.iloc[0]]
    s["m"] = s.method.map(short)
    pred = s[~s.m.str.contains("ceiling")].sort_values("cp_median")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(pred.m, pred.cp_median, color="0.55")
    for i, (_, r) in enumerate(pred.iterrows()):
        c = s[s.m == r.m.replace("ISOMAP+MLP+", "ceiling ")]
        if len(c):
            ax.plot(c.cp_median.iloc[0], i, "k|", ms=12)
    ax.set_xlabel("median relative L2 error of Cp (%)   (| = latent ceiling)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=300)
    plt.close(fig)


def error_vs_mach(name, method_key, out):
    f = R / name / "per_case.csv"
    if not f.exists():
        return
    p = pd.read_csv(f)
    p = p[p.test == "all"] if (p.test == "all").any() else p
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for m, mk in ((method_key, "o"), ("POD+MLP", "x")):
        q = p[p.method == m]
        ax.scatter(q.Mach, q.err_cp, s=8, marker=mk, label=short(m), alpha=0.7)
    fl = p[(p.method == method_key) & (p.status == "flagged")]
    ax.scatter(fl.Mach, fl.err_cp, s=40, facecolors="none", edgecolors="r", label="flagged (drift)")
    ax.set_yscale("log")
    ax.set_xlabel("Mach")
    ax.set_ylabel("Cp error (%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=300)
    plt.close(fig)


def learning_curve():
    f = R / "e05_learning_curve" / "learning_curve.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[~d.method.str.startswith("ceiling")]
    g = d.groupby(["method", "n_train"]).cp_median.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(4, 2.8))
    for m in g:
        ax.plot(g.index, g[m], "o-", ms=3, label=short(m))
    ax.set_xlabel("training cases")
    ax.set_ylabel("median Cp error (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curve.png", dpi=300)
    plt.close(fig)


def example_cp(name, methods, out):
    f = R / name / "pred_test100.npz"
    if not f.exists():
        return
    z = np.load(f)
    test, xy = data.base_test(), data.surface_xy()
    up = data.surface_sides()[0]
    per = pd.read_csv(R / name / "per_case.csv")
    sh = per[(per.method == methods[0]) & per.shock].sort_values("err_cp")
    i = int(np.where(test.ids == sh.id.iloc[len(sh) // 2])[0][0])
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot(xy[up, 0], test.cp[i, up], "k-", lw=1.5, label="CFD")
    for m in methods:
        key = m.replace(" ", "").replace("|", "__")
        if key in z:
            ax.plot(xy[up, 0], z[key][i, :451][up], lw=1, label=short(m))
    ax.invert_yaxis()
    M, A, Re = test.X[i]
    ax.set_title(f"upper surface, M={M:.3f}, a={A:.2f}, Re={Re/1e6:.1f}e6", fontsize=8)
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=300)
    plt.close(fig)


bars("e01_baseline", "e01_methods.png", "E1: 400 train, 100 test")
bars("e10_routes_plain", "e10_routes_plain.png", "E10: ISOMAP vs autoencoder vs POD")
bars("e10_routes_registered", "e10_routes_registered.png", "E10: shock-registered")
learning_curve()
error_vs_mach("e06_extended_all", "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)", "e06_error_vs_mach.png")
example_cp("e01_baseline", ["ISOMAP+MLP | Convex (Eq. 7 with w >= 0)", "ISOMAP+MLP | Mufti (affine, Eq. 6-8)", "POD+MLP"],
           "e01_example_cp.png")
print("figures in", FIG)
