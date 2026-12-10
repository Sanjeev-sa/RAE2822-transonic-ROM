"""Result figures: accuracy over seeds, surface predictions, error maps, best-possible vs actual error,
learning curve, shocks, integrated loads, physical admissibility, data fidelity and extrapolation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config, data, forces, shock
from ..metrics import rel_l2
from . import rom
from .pof import C, LABEL, ONE, TWO, panel, save, surface

R2 = config.ROOT / "results_v2"
R1 = config.ROOT / "results"
KEYS = {"ae": ("e14_global", "AE+MLP__decoder"), "direct": ("e21_direct_joint_s0", "DirectMLP"),
        "convex": ("e14_global", "ISOMAP+MLP__Convex(Eq.7withw>=0)"),
        "affine": ("e14_global", "ISOMAP+MLP__Mufti(affine,Eq.6-8)"),
        "knn": ("e14_global", "ISOMAP+MLP__KNN(inversedistance,kbyCV)"),
        "pod": ("e14_global", "POD+MLP"), "krig": ("e14_global", "POD+Kriging")}
SUMMARY = {"ae": "AE+MLP | decoder", "convex": "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)",
           "affine": "ISOMAP+MLP | Mufti (affine, Eq. 6-8)", "knn": "ISOMAP+MLP | KNN (inverse distance, k by CV)",
           "pod": "POD+MLP", "krig": "POD+Kriging"}
MAIN = ("ae", "convex", "affine", "krig")
STYLE = {"cfd": dict(color=C["cfd"], lw=1.3), "ae": dict(color=C["ae"], lw=1.0),
         "direct": dict(color=C["direct"], lw=1.0, ls="-."), "convex": dict(color=C["convex"], lw=1.0, ls="--"),
         "affine": dict(color=C["affine"], lw=1.0, ls=(0, (1, 1))), "krig": dict(color=C["krig"], lw=1.0, ls=":")}


def _test():
    return data.re_varied_pool()[1]


def preds(test):
    """method -> (cp, cf) on the 160 test cases, rows in the order of `test`"""
    out = {}
    for m, (folder, key) in KEYS.items():
        z = np.load(R2 / folder / "pred_all.npz")
        order = {int(i): k for k, i in enumerate(z["ids"])}
        P = z[key][[order[int(i)] for i in test.ids]]
        n = test.cp.shape[1]
        out[m] = (P[:, :n], P[:, n:])
    return out


def fig_accuracy():
    st = rom.seed_stats().set_index("Method")
    names = {"ae": "AE + MLP", "direct": "Direct MLP (no latent space)",
             "convex": "ISOMAP + MLP + convex back-map (proposed)",
             "affine": "ISOMAP + MLP + affine back-map (Mufti et al.)", "knn": "ISOMAP + MLP + KNN back-map",
             "pod": "POD + MLP", "local": "Regime-local POD + Kriging", "krig": "POD + Kriging"}
    order = ["ae", "direct", "convex", "affine", "knn", "pod", "local", "krig"]
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.5), sharey=True)
    y = np.arange(len(order))[::-1]
    for k, (q, lab) in enumerate((("cp_median", "$C_p$"), ("cf_median", "$C_f$"))):
        a = ax[k]
        for yi, m in zip(y, order):
            r = st.loc[names[m]]
            main = m in MAIN or m == "direct"
            a.errorbar(r[q], yi, xerr=r[q + "_std"], fmt="o", ms=4 if main else 3, capsize=2, lw=0.8,
                       color=C[m] if main else "#9a9a9a", mfc=C[m] if main else "white")
            a.text(r[q] + r[q + "_std"] + 0.12, yi, f"{r[q]:.2f}", va="center", fontsize=6.2)
        a.set(xlabel=f"median relative $L_2$ error of {lab} (%)", xlim=(0, 6.2))
        panel(a, "ab"[k])
    ax[0].set_yticks(y, [LABEL.get(m, m) if m != "local" else LABEL["local"] for m in order], fontsize=6.8)
    ax[0].tick_params(axis="y", which="minor", left=False, right=False)
    fig.tight_layout(w_pad=0.8)
    return save(fig, "fig14_accuracy")


def _median_case(err, mask):
    idx = np.where(mask)[0]
    return idx[np.argsort(err[idx])[len(idx) // 2]]


def fig_cpcf(test, P):
    xy, sides = data.surface_xy(), data.surface_sides()
    M = test.X[:, 0]
    err = rel_l2(test.cp, P["ae"][0])
    picks = [_median_case(err, M < 0.8), _median_case(err, (M >= 0.8) & (M < 1)), _median_case(err, M >= 1)]
    fig, ax = plt.subplots(2, 3, figsize=(TWO, 3.7), sharex=True)
    for j, i in enumerate(picks):
        surface(ax[0, j], xy, test.cp[i], sides, label="CFD (SU2 RANS–SA)", **STYLE["cfd"])
        surface(ax[1, j], xy, 1e3 * test.cf[i], sides, **STYLE["cfd"])
        for m in MAIN:
            surface(ax[0, j], xy, P[m][0][i], sides, label=LABEL[m], **STYLE[m])
            surface(ax[1, j], xy, 1e3 * P[m][1][i], sides, **STYLE[m])
        ax[0, j].invert_yaxis()
        Mi, ai, Re = test.X[i]
        ax[0, j].set_title(f"$M_\\infty$={Mi:.3f}, $\\alpha$={ai:.2f}$^\\circ$, $Re$={Re / 1e6:.2f}$\\times10^6$", fontsize=7)
        ax[1, j].set_xlabel("$x/c$")
        panel(ax[0, j], "abc"[j]); panel(ax[1, j], "def"[j])
    ax[0, 0].set_ylabel("$C_p$"); ax[1, 0].set_ylabel("$|C_f|\\times10^3$")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.4, w_pad=0.6)
    return save(fig, "fig15_cpcf"), picks


def fig_hard_case(test, P):
    """the AE case at the 90th percentile of the transonic band: where the models still miss"""
    xy, sides = data.surface_xy(), data.surface_sides()
    M = test.X[:, 0]
    err = rel_l2(test.cp, P["ae"][0])
    idx = np.where((M >= 0.8) & (M < 1))[0]
    i = idx[np.argsort(err[idx])[int(0.9 * (len(idx) - 1))]]
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.3))
    surface(ax[0], xy, test.cp[i], sides, label="CFD", **STYLE["cfd"])
    surface(ax[1], xy, 1e3 * test.cf[i], sides, **STYLE["cfd"])
    for m in ("ae", "direct", "convex", "krig"):
        surface(ax[0], xy, P[m][0][i], sides, label=LABEL[m], **STYLE[m])
        surface(ax[1], xy, 1e3 * P[m][1][i], sides, **STYLE[m])
    ax[0].invert_yaxis()
    ax[0].set(xlabel="$x/c$", ylabel="$C_p$")
    ax[1].set(xlabel="$x/c$", ylabel="$|C_f|\\times10^3$")
    Mi, ai, Re = test.X[i]
    fig.suptitle(f"90th-percentile transonic test case: $M_\\infty$={Mi:.3f}, $\\alpha$={ai:.2f}$^\\circ$, "
                 f"$Re$={Re / 1e6:.2f}$\\times10^6$ (AE $C_p$ error {err[i]:.1f} %)", fontsize=7.5, y=1.0)
    ax[0].legend(fontsize=6, loc="lower right")
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout(w_pad=1.0)
    return save(fig, "fig16_hard_case")


def fig_error_mach(test, P):
    M = test.X[:, 0]
    edges = np.array([0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2])
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.3), sharey=False)
    for k, (field, lab) in enumerate(((0, "$C_p$"), (1, "$C_f$"))):
        a = ax[k]
        truth = test.cp if field == 0 else test.cf
        for m in ("ae", "direct", "convex", "affine", "krig"):
            e = rel_l2(truth, P[m][field])
            med, lo, hi = [], [], []
            for a0, a1 in zip(edges[:-1], edges[1:]):
                q = e[(M >= a0) & (M < a1 + (1e-9 if a1 == 1.2 else 0))]
                med.append(np.median(q)); lo.append(np.percentile(q, 25)); hi.append(np.percentile(q, 75))
            st = {kk: v for kk, v in STYLE[m].items() if kk != "lw"}
            a.plot(mid, med, marker="o", ms=2.5, label=LABEL[m], lw=1.0, **st)
            if m in ("ae", "krig"):
                a.fill_between(mid, lo, hi, color=C[m], alpha=0.15, lw=0)
        a.axvspan(0.8, 1.0, color="0.92", zorder=0)
        a.set(xlabel="$M_\\infty$", ylabel=f"{lab} error per case (%)", yscale="log")
        panel(a, "ab"[k])
    ax[0].text(0.9, 0.95, "transonic", transform=ax[0].get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return save(fig, "fig17_error_mach")


def _seeds(folders, method, col="cp_median", test="all"):
    v = []
    for f in folders:
        s = pd.read_csv(R2 / f / "summary.csv")
        q = s[(s.test == test) & (s.method == method)]
        v += list(q[col])
    return np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0


def fig_ceiling():
    """best possible error of each latent space (true code mapped back) against the actual error"""
    routes = [("POD", "ceiling | POD projection", "POD+MLP", C["pod"]),
              ("ISOMAP + KNN", "ceiling | KNN (inverse distance, k by CV)", SUMMARY["knn"], C["knn"]),
              ("ISOMAP + affine", "ceiling | Mufti (affine, Eq. 6-8)", SUMMARY["affine"], C["affine"]),
              ("ISOMAP + convex", "ceiling | Convex (Eq. 7 with w >= 0)", SUMMARY["convex"], C["convex"]),
              ("autoencoder", "ceiling | decoder", SUMMARY["ae"], C["ae"])]
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.3))
    x = np.arange(len(routes))
    for k, (col, lab) in enumerate((("cp_median", "$C_p$"), ("cf_median", "$C_f$"))):
        a = ax[k]
        for j, (name, ceil, act, c) in enumerate(routes):
            cm, cs = _seeds(rom.JOINT, ceil, col)
            am, as_ = _seeds(rom.JOINT, act, col)
            a.bar(j - 0.19, cm, 0.36, color=c, alpha=0.45, ec=c, lw=0.6)
            a.bar(j + 0.19, am, 0.36, yerr=as_, color=c, ec="k", lw=0.4, capsize=1.5, error_kw=dict(lw=0.6))
            a.text(j + 0.19, am + as_ + 0.1, f"{am:.2f}", ha="center", fontsize=5.8)
            a.text(j - 0.19, cm + 0.1, f"{cm:.2f}", ha="center", fontsize=5.8, color="0.3")
        a.set_xticks(x, [r[0] for r in routes], rotation=20, ha="right", fontsize=6.8)
        a.tick_params(axis="x", which="minor", bottom=False, top=False)
        a.set(ylabel=f"median {lab} error (%)")
        panel(a, "ab"[k])
    from matplotlib.patches import Patch
    ax[0].legend([Patch(fc="0.6", alpha=0.45, ec="0.4"), Patch(fc="0.4", ec="k")],
                 ["best possible (true latent code)", "actual (MLP-predicted code)"], fontsize=6, loc="upper right")
    ax[0].set_ylim(0, 6.3); ax[1].set_ylim(0, 5.4)
    fig.tight_layout(w_pad=1.0)
    return save(fig, "fig18_ceiling")


def fig_learning():
    lc = pd.read_csv(R2 / "e13_revaried_learning_curve" / "learning_curve.csv")
    lc = lc[lc.test == "all"]
    fig, ax = plt.subplots(figsize=(ONE, 2.4))
    for key, m in (("ae", SUMMARY["ae"]), ("convex", SUMMARY["convex"]), ("affine", SUMMARY["affine"]),
                   ("pod", "POD+MLP"), ("krig", "POD+Kriging")):
        q = lc[lc.method == m].groupby("n_train").cp_median.mean()
        ax.plot(q.index, q.values, marker="o", ms=2.5, color=C[key], lw=0.9, label=LABEL[key].split(" (")[0])
    for key, m in (("ae", "ceiling | decoder"), ("pod", "ceiling | POD projection")):
        q = lc[lc.method == m].groupby("n_train").cp_median.mean()
        ax.plot(q.index, q.values, ls="--", color=C[key], lw=0.8, label=f"best possible, {'AE' if key == 'ae' else 'POD'}")
    ax.set(xlabel="number of training cases", ylabel="median $C_p$ error (%)", yscale="log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.legend(fontsize=5.4, loc="lower left", ncol=1)
    ax.set_ylim(0.35, 30)
    return save(fig, "fig19_learning")


def _shocks(cp, M):
    xy = data.surface_xy()
    up, x = shock.upper_surface(xy)
    out = np.array([shock.detect(c, m, up, x) for c, m in zip(cp, M)], dtype=float)
    return out[:, 0].astype(bool), out[:, 1], out[:, 2]


def fig_shock(test, P):
    M = test.X[:, 0]
    has, xs, jump = _shocks(test.cp, M)
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.5))
    for m, mk in (("ae", "o"), ("convex", "s"), ("krig", "^")):
        h, x, j = _shocks(P[m][0], M)
        ok = has & h
        ax[0].plot(xs[ok], x[ok], mk, ms=2.8, mfc="none", mew=0.6, color=C[m],
                   label=f"{LABEL[m].split(' (')[0]}: found {ok.sum()}/{has.sum()}")
        ax[1].plot(jump[ok], j[ok], mk, ms=2.8, mfc="none", mew=0.6, color=C[m])
    for a, lim in ((ax[0], (0.1, 0.8)), (ax[1], (0, 1.6))):
        a.plot(lim, lim, color="k", lw=0.5)
        a.set(xlim=lim, ylim=lim, aspect="equal")
    ax[0].set(xlabel="CFD shock position $x_s/c$", ylabel="predicted $x_s/c$")
    ax[1].set(xlabel="CFD pressure jump $\\Delta C_p$", ylabel="predicted $\\Delta C_p$")
    ax[0].legend(fontsize=5.8, loc="lower right")
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout(w_pad=1.5)
    return save(fig, "fig20_shock")


def fig_loads(test, P):
    a_deg = test.X[:, 1]
    CL, CD, CM = forces.coefficients(test.cp, test.cf, a_deg)
    fig, ax = plt.subplots(1, 3, figsize=(TWO, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for m, mk in (("ae", "o"), ("direct", "D"), ("krig", "^")):
        cl, cd, _ = forces.coefficients(P[m][0], P[m][1], a_deg)
        ax[0].plot(CL, cl, mk, ms=2.4, mfc="none", mew=0.5, color=C[m], label=LABEL[m])
        ax[1].plot(1e4 * CD, 1e4 * cd, mk, ms=2.4, mfc="none", mew=0.5, color=C[m])
    for a, lim in ((ax[0], (-0.2, 1.15)), (ax[1], (60, 2000))):
        a.plot(lim, lim, color="k", lw=0.5)
        a.set(xlim=lim, ylim=lim)
    ax[1].set(xscale="log", yscale="log")
    ax[0].set(xlabel="CFD $C_L$", ylabel="ROM $C_L$")
    ax[1].set(xlabel="CFD $C_D$ (counts)", ylabel="ROM $C_D$ (counts)")
    ax[0].legend(fontsize=5.8, loc="upper left")
    order = ["ae", "direct", "convex", "affine", "pod", "krig"]
    errs = []
    for m in order:
        _, cd, _ = forces.coefficients(P[m][0], P[m][1], a_deg)
        errs.append(1e4 * np.abs(cd - CD))
    b = ax[2].boxplot(errs, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                      medianprops=dict(color="k", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    for patch, m in zip(b["boxes"], order):
        patch.set(fc=C[m], alpha=0.6, lw=0.5)
    ax[2].set_yticks(range(1, len(order) + 1), [LABEL[m].split(" (")[0].replace("ISOMAP + ", "") for m in order],
                     fontsize=6.3)
    ax[2].tick_params(axis="y", which="minor", left=False, right=False)
    ax[2].invert_yaxis()
    ax[2].set(xlabel="$|\\Delta C_D|$ (counts)", xscale="log")
    for k, a in enumerate(ax):
        panel(a, "abc"[k])
    fig.tight_layout(w_pad=0.6)
    return save(fig, "fig21_loads")


def fig_admissibility(test, P):
    p = pd.read_csv(R2 / "e17_forces_physics" / "physics_consistency.csv")
    p = p[p.split == "all"]
    keys = {"ae": "AE+MLP__decoder", "direct": "DirectMLP", "convex": "ISOMAP+MLP__Convex(Eq.7withw>=0)",
            "affine": "ISOMAP+MLP__Mufti(affine,Eq.6-8)", "knn": "ISOMAP+MLP__KNN(inversedistance,kbyCV)",
            "pod": "POD+MLP", "krig": "POD+Kriging"}
    src = {"direct": ["e21_direct_joint_s0", "e21_direct_joint_s1", "e21_direct_joint_s2"]}
    order = ["convex", "knn", "ae", "direct", "pod", "krig", "affine"]
    neg, vac = [], []
    for m in order:
        q = p[(p.source.isin(src.get(m, rom.JOINT))) & (p.method == keys[m])]
        neg.append(q.cf_negative.mean()); vac.append(q.vacuum_violations.mean())
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(order))
    ax[0].barh(y, neg, color=[C[m] for m in order], height=0.6)
    for yi, v, w in zip(y, neg, vac):
        ax[0].text(v + 3, yi, f"{v:.0f}" + (f"  (+{w:.0f} below vacuum $C_p$)" if w > 0 else ""), va="center", fontsize=6)
    ax[0].set_yticks(y, [LABEL[m].split(" (")[0] for m in order], fontsize=6.6)
    ax[0].tick_params(axis="y", which="minor", left=False, right=False)
    ax[0].invert_yaxis()
    ax[0].set(xlabel="surface nodes with $C_f<0$ (160 test cases, mean of 3 seeds)", xlim=(0, 290))
    # cases with at least one negative-Cf node, seed 0
    frac = [100 * np.mean((P[m][1] < 0).any(1)) for m in order]
    ax[1].barh(y, frac, color=[C[m] for m in order], height=0.6)
    for yi, v in zip(y, frac):
        ax[1].text(v + 0.5, yi, f"{v:.1f} %", va="center", fontsize=6)
    ax[1].set_yticks(y, [""] * len(order))
    ax[1].tick_params(axis="y", which="minor", left=False, right=False)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="test cases with any $C_f<0$ (%), seed 0", xlim=(0, max(frac) * 1.35 + 1))
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout(w_pad=0.5)
    return save(fig, "fig22_admissibility")


def fig_fidelity():
    """same split and models; only the CFD database changes (original mesh vs verified fine mesh)"""
    order = ["ae", "convex", "affine", "knn", "pod"]
    v1 = pd.read_csv(R1 / "e14_global" / "summary.csv")
    v2 = pd.read_csv(R2 / "e14_global" / "summary.csv")
    fig, ax = plt.subplots(figsize=(ONE, 2.3))
    x = np.arange(len(order))
    for k, (df, lab, a) in enumerate(((v1, "original mesh ($y^+\\approx30$)", 0.4), (v2, "verified mesh ($y^+<1$)", 1.0))):
        vals = [df[(df.test == "all") & (df.method == SUMMARY[m])].cp_median.iloc[0] for m in order]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=[C[m] for m in order], alpha=a, ec="k", lw=0.3,
               label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.38, v * 1.08, f"{v:.1f}", ha="center", fontsize=5.6)
    ax.set_xticks(x, ["AE + MLP", "convex", "affine", "KNN", "POD + MLP"], fontsize=6.5)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set(ylabel="median $C_p$ error (%), seed 0", yscale="log")
    ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_ylim(1, 60)
    ax.legend(fontsize=6, loc="upper center", ncol=2, columnspacing=0.8)
    return save(fig, "fig23_fidelity")


def fig_extrapolation():
    base = pd.read_csv(R2 / "e01_baseline" / "summary.csv")
    base = base[base.test == base.test.unique()[0]]
    order = [("convex", SUMMARY["convex"]), ("affine", SUMMARY["affine"]), ("knn", SUMMARY["knn"]),
             ("pod", "POD+MLP"), ("krig", "POD+Kriging")]
    dirs = [("inside the range", None), ("beyond $Re$", "e03_extrap_reynolds"), ("beyond $\\alpha$", "e03_extrap_aoa"),
            ("beyond $M_\\infty$", "e03_extrap_mach")]
    fig, ax = plt.subplots(figsize=(TWO * 0.62, 2.3))
    w = 0.16
    for j, (m, name) in enumerate(order):
        vals = []
        for lab, folder in dirs:
            s = base if folder is None else pd.read_csv(R2 / folder / "summary.csv")
            vals.append(s[s.method == name].cp_median.iloc[0])
        ax.bar(np.arange(4) + (j - 2) * w, vals, w * 0.92, color=C[m], label=LABEL[m].split(" (")[0])
    ax.set_xticks(range(4), [d[0] for d in dirs])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set(ylabel="median $C_p$ error (%)")
    ax.legend(fontsize=5.8, loc="upper left")
    return save(fig, "fig24_extrapolation")


def build():
    test = _test()
    P = preds(test)
    out = [fig_accuracy()]
    f, picks = fig_cpcf(test, P)
    out += [f, fig_hard_case(test, P), fig_error_mach(test, P), fig_ceiling(), fig_learning(), fig_shock(test, P),
            fig_loads(test, P), fig_admissibility(test, P), fig_fidelity(), fig_extrapolation()]
    return out
