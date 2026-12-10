"""CFD figures: convergence, wall resolution, mesh study, grid convergence, Case 9 validation, database physics."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm, colors

from .. import config, data
from . import cfd as cfd_tables
from .pof import C, SETS, ONE, TWO, panel, save, surface

V2 = config.DATA / "v2"
GCI = config.ROOT.parent / "report" / "tools" / "gci.csv"
CELLS = {"L1": 26540, "L2": 58901, "L3": 131144}


def _cases():
    return pd.read_csv(V2 / "cases.csv")


def _pick(c, mach, aoa=2.5):
    q = c[(c.status == "clean") & (c.set != "validation")]
    return int(q.iloc[np.argmin(abs(q.Mach - mach) / 0.05 + abs(q.AOA - aoa) / 2)].id)


def fig_convergence():
    """residual history, force history, iterations to converge"""
    c, h = _cases(), np.load(V2 / "history.npz")
    fig, ax = plt.subplots(1, 3, figsize=(TWO, 2.1))
    cols = ("#0072B2", "#D55E00", "#009E73")
    for col, m in zip(cols, (0.70, 0.85, 1.15)):
        cid = _pick(c, m)
        t = h[f"{cid:04d}"]
        r = c[c.id == cid].iloc[0]
        lab = f"$M_\\infty$ = {r.Mach:.2f}, $\\alpha$ = {r.AOA:.1f}$^\\circ$"
        ax[0].plot(t[:, 0], t[:, 3], color=col, lw=0.8, label=lab)
        ax[1].plot(t[:, 0], t[:, 1] / t[-1, 1], color=col, lw=0.8)
        ax[1].plot(t[:, 0], t[:, 2] / t[-1, 2], color=col, lw=0.8, ls="--")
    ax[0].set(xlabel="iteration", ylabel="$\\log_{10}$ rms$(\\rho)$")
    ax[0].legend(fontsize=6, loc="upper right")
    ax[1].set(xlabel="iteration", ylabel="$C_L/C_{L,\\mathrm{final}}$,  $C_D/C_{D,\\mathrm{final}}$", ylim=(0.8, 1.2))
    ax[1].text(0.97, 0.06, "solid $C_L$, dashed $C_D$", transform=ax[1].transAxes, ha="right", fontsize=6.5)
    q = c[c.set != "validation"]
    ax[2].hist([q[q.Mach < 0.8].iters, q[(q.Mach >= 0.8) & (q.Mach < 1)].iters, q[q.Mach >= 1].iters],
               bins=np.arange(0, 10250, 250), stacked=True, color=cols, lw=0,
               label=["$M_\\infty<0.8$", "$0.8\\leq M_\\infty<1$", "$M_\\infty\\geq1$"])
    ax[2].set(xlabel="iterations to convergence", ylabel="cases")
    ax[2].legend(fontsize=6)
    for k, a in enumerate(ax):
        panel(a, "abc"[k])
    fig.tight_layout(w_pad=0.8)
    return save(fig, "fig05_convergence")


def fig_yplus():
    """wall y+ along the chord and the maximum per case"""
    c = _cases()
    s = np.load(V2 / "surface.npz")
    ids = list(s["ids"])
    xy, sides = data.surface_xy(), data.surface_sides()
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.1), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for col, m in zip(("#0072B2", "#D55E00", "#009E73"), (0.70, 0.85, 1.15)):
        cid = _pick(c, m)
        r = c[c.id == cid].iloc[0]
        surface(ax[0], xy, s["yplus"][ids.index(cid)], sides, color=col, lw=0.8,
                label=f"$M_\\infty$ = {r.Mach:.2f}, $Re$ = {r.Re / 1e6:.1f}$\\times10^6$")
    ax[0].axhline(1, color="k", lw=0.5, ls=":")
    ax[0].set(xlabel="$x/c$", ylabel="$y^+$ of the first cell", ylim=(0, 1.42))
    ax[0].legend(fontsize=5.8, loc="upper center", ncol=3, columnspacing=0.8, handlelength=1.2)
    q = c[c.set != "validation"]
    ax[1].hist(q.yplus_max, bins=np.linspace(0.3, 1.05, 31), color="#0072B2", lw=0)
    ax[1].axvline(1, color="k", lw=0.5, ls=":")
    ax[1].set(xlabel="maximum $y^+$ per case", ylabel="cases")
    panel(ax[0], "a"); panel(ax[1], "b")
    fig.tight_layout(w_pad=1.0)
    return save(fig, "fig06_yplus")


def fig_mesh_study(cases=("case9", "1065")):
    """original mesh (y+ ~ 30) against the production mesh, both converged"""
    import csv
    xy, sides = data.surface_xy(), data.surface_sides()
    info = {r["case"]: r for r in csv.DictReader(open(config.ROOT / "cfd" / "mesh_study" / "cases.csv"))}
    fig, ax = plt.subplots(2, 2, figsize=(TWO, 3.7), sharex=True)
    for j, cid in enumerate(cases):
        for mesh, col, ls, lab in (("old", "#D55E00", "--", "original mesh, $y^+\\approx30$"),
                                   ("fine", "#000000", "-", "production mesh, $y^+<1$")):
            cp, cf = cfd_tables._mesh_run(mesh, cid)
            surface(ax[0, j], xy, cp, sides, color=col, ls=ls, lw=0.9, label=lab)
            surface(ax[1, j], xy, cf * 1e3, sides, color=col, ls=ls, lw=0.9)
        r = info[cid]
        ttl = "RAE2822 Case 9" if cid == "case9" else f"case {cid}"
        ax[0, j].set_title(f"{ttl}: $M_\\infty$ = {float(r['mach']):.3f}, $\\alpha$ = {float(r['aoa']):.2f}$^\\circ$")
        ax[0, j].invert_yaxis()
        ax[1, j].set_xlabel("$x/c$")
        panel(ax[0, j], "ab"[j]); panel(ax[1, j], "cd"[j])
    ax[0, 0].set_ylabel("$C_p$"); ax[1, 0].set_ylabel("$|C_f|\\times10^3$")
    ax[0, 0].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout(h_pad=0.6)
    return save(fig, "fig07_mesh_study")


def fig_gci():
    """force coefficients on three grids against grid spacing, with the Richardson-extrapolated value"""
    g = pd.read_csv(GCI)
    h = {k: (CELLS["L3"] / n) ** 0.5 for k, n in CELLS.items()}        # h / h_finest
    names = {"case9": "Case 9, $M_\\infty$=0.729", "0154": "$M_\\infty$=0.672, $\\alpha$=4.9$^\\circ$",
             "1045": "$M_\\infty$=1.157", "1065": "$M_\\infty$=0.860 (two shocks)"}
    cols = {"case9": "#000000", "0154": "#0072B2", "1045": "#009E73", "1065": "#D55E00"}
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 2.2))
    for k, q in enumerate(("CL", "CD")):
        a = ax[k]
        for case, col in cols.items():
            if case == "1065":                    # not in the asymptotic range: reported separately
                continue
            r = g[(g.case == case) & (g.quantity == q)].iloc[0]
            ext = r.extrapolated if case != "1065" else r.L3
            v = [r[L] for L in ("L1", "L2", "L3")]
            a.plot([h["L1"], h["L2"], h["L3"]], [100 * (x - ext) / ext for x in v], marker="o", color=col, ms=3,
                   lw=0.8, label=names[case])
        a.plot(0, 0, "*", color="k", ms=6, label="Richardson extrapolation")
        a.axvline(h["L2"], color="0.6", lw=0.5, ls=":")
        a.text(h["L2"], 0.97, " production", transform=a.get_xaxis_transform(), fontsize=6, va="top")
        a.set(xlabel="relative grid spacing $h/h_{L3}$", xlim=(-0.08, 2.4),
              ylabel=f"$({q[0]}_{q[1]} - {q[0]}_{{{q[1]},\\mathrm{{ext}}}})/{q[0]}_{{{q[1]},\\mathrm{{ext}}}}$ (%)"
              .replace("C_L", "C_L").replace("C_D", "C_D"))
        panel(a, "ab"[k])
    ax[0].set_ylabel("$(C_L-C_{L,\\mathrm{ext}})/C_{L,\\mathrm{ext}}$ (%)")
    ax[1].set_ylabel("$(C_D-C_{D,\\mathrm{ext}})/C_{D,\\mathrm{ext}}$ (%)")
    ax[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout(w_pad=1.2)
    return save(fig, "fig08_gci")


def fig_validation():
    """Case 9: present SU2, NASA WIND (same SA model) and experiment, with the shock region enlarged"""
    xy, sides = data.surface_xy(), data.surface_sides()
    case = data.validation_case9()
    exp = cfd_tables.read_experiment(config.ROOT / "cfd" / "experiment" / "cp.exp.gen")
    wind = cfd_tables.read_experiment(config.ROOT / "cfd" / "experiment" / "cp.wind.gen")
    fig, ax = plt.subplots(figsize=(ONE, 2.8))
    for a in (ax, ax.inset_axes([0.5, 0.04, 0.47, 0.31])):
        surface(a, xy, case.cp[0], sides, color=C["ae"], lw=1.0, label="present, SU2 RANS–SA")
        a.plot(wind[:, 0], wind[:, 1], "--", color=C["wind"], lw=0.9, label="NASA WIND, SA (NPARC)")
        a.plot(exp[:, 0], exp[:, 1], "o", ms=2.6, mfc="none", mew=0.6, color=C["exp"], label="experiment (Cook et al.)")
        a.invert_yaxis()
    ins = ax.child_axes[0]
    ins.set(xlim=(0.44, 0.66), ylim=(-0.35, -1.3))
    ins.tick_params(labelsize=5.5)
    ins.set_xticks([0.45, 0.55, 0.65])
    ax.indicate_inset_zoom(ins, edgecolor="0.5", lw=0.5)
    ax.set(xlabel="$x/c$", ylabel="$C_p$")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title("$M_\\infty$ = 0.729, $\\alpha$ = 2.31$^\\circ$, $Re$ = 6.5$\\times10^6$", fontsize=7.5)
    return save(fig, "fig09_validation")


def fig_physics():
    """what the database contains: Cp family across Mach, Re effect on Cf, lift and drag rise"""
    c = _cases()
    s = np.load(V2 / "surface.npz")
    ids = list(s["ids"])
    xy, sides = data.surface_xy(), data.surface_sides()
    clean = c[(c.status == "clean") & (c.set != "validation")]
    fig, ax = plt.subplots(2, 2, figsize=(TWO, 4.3))
    # (a) Cp at alpha ~ 2-3 deg across Mach
    q = clean[(clean.AOA.between(2.0, 3.0)) & (clean.Re.between(5.5e6, 8e6))].sort_values("Mach")
    q = q.iloc[np.linspace(0, len(q) - 1, 14).astype(int)]
    norm = colors.Normalize(0.6, 1.2)
    cmap = plt.get_cmap("viridis")
    for r in q.itertuples():
        surface(ax[0, 0], xy, s["cp"][ids.index(r.id)], sides, color=cmap(norm(r.Mach)), lw=0.7)
    ax[0, 0].invert_yaxis()
    ax[0, 0].set(xlabel="$x/c$", ylabel="$C_p$", title="$\\alpha$ = 2–3$^\\circ$")
    cb = fig.colorbar(cm.ScalarMappable(norm, cmap), ax=ax[0, 0], pad=0.02, aspect=25)
    cb.set_label("$M_\\infty$")
    cb.ax.tick_params(labelsize=6.5)
    # (b) Re effect on Cf at similar Mach and AoA
    q = clean[(clean.Mach.between(0.66, 0.70)) & (clean.AOA.between(1.5, 2.5))].sort_values("Re")
    q = q.iloc[np.linspace(0, len(q) - 1, min(6, len(q))).astype(int)]
    norm2 = colors.Normalize(3, 8)
    cmap2 = plt.get_cmap("plasma")
    for r in q.itertuples():
        ax[0, 1].plot(xy[sides[0], 0], 1e3 * s["cf"][ids.index(r.id)][sides[0]], color=cmap2(norm2(r.Re / 1e6)), lw=0.7)
    ax[0, 1].set(xlabel="$x/c$", ylabel="upper-surface $|C_f|\\times10^3$", ylim=(0, 7),
                 title="$M_\\infty$ = 0.66–0.70, $\\alpha$ = 1.5–2.5$^\\circ$")
    cb = fig.colorbar(cm.ScalarMappable(norm2, cmap2), ax=ax[0, 1], pad=0.02, aspect=25)
    cb.set_label("$Re\\ (\\times10^6)$")
    cb.ax.tick_params(labelsize=6.5)
    # (c, d) lift and drag against Mach, coloured by AoA
    norm3 = colors.Normalize(0, 5)
    for a, col, lab, sc in ((ax[1, 0], "CL", "$C_L$", 1), (ax[1, 1], "CD", "$C_D$ (counts)", 1e4)):
        sct = a.scatter(clean.Mach, clean[col] * sc, c=clean.AOA, cmap="cividis", norm=norm3, s=2.5, lw=0)
        a.set(xlabel="$M_\\infty$", ylabel=lab)
        cb = fig.colorbar(sct, ax=a, pad=0.02, aspect=25)
        cb.set_label("$\\alpha$ (deg)")
        cb.ax.tick_params(labelsize=6.5)
    ax[1, 1].set_yscale("log")
    for k, a in enumerate(ax.flat):
        panel(a, "abcd"[k])
    fig.subplots_adjust(hspace=0.42, wspace=0.42)
    return save(fig, "fig10_physics")


def build():
    return [fig_convergence(), fig_yplus(), fig_mesh_study(), fig_gci(), fig_validation(), fig_physics()]
