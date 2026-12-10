"""Flow-field figures from E22: CFD Mach fields across regimes, CFD against field ROMs, and error maps.
Contours are drawn on the CFD mesh itself (shared by all cases), so nothing is interpolated."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

from .. import config, data
from .pof import TWO, panel, save

E22 = config.RESULTS / "e22_field_rom"
VIEW = (-0.25, 1.35, -0.45, 0.55)
ROMS = (("ae", "AE + MLP"), ("convex", "ISOMAP + convex"), ("krig", "POD + Kriging"))
LEVELS = np.linspace(0, 1.6, 33)


def load(path=None):
    z = np.load(path or E22 / "pred_fields.npz")
    tri = Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"])
    return z, tri


def _airfoil(ax):
    xy, (up, lo) = data.surface_xy(), data.surface_sides()
    loop = np.r_[up, lo[::-1]]
    ax.fill(xy[loop, 0], xy[loop, 1], color="#d9d9d9", ec="k", lw=0.4, zorder=3)


def _frame(ax, title=None):
    ax.set(xlim=VIEW[:2], ylim=VIEW[2:], aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.tick_params(which="both", top=False, right=False, bottom=False, left=False)
    if title:
        ax.set_title(title, fontsize=7.5, pad=2)
    _airfoil(ax)


def _mach(ax, tri, m):
    cs = ax.tricontourf(tri, np.asarray(m, float), levels=LEVELS, cmap="turbo", extend="max")
    ax.tricontour(tri, np.asarray(m, float), levels=[1.0], colors="k", linewidths=0.6)
    return cs


def picks(z, method="ae"):
    """test cases at the median field error of `method` in each Mach band"""
    M = z["X"][:, 0]
    t, p = z["cfd_mach"].astype(float), z[f"{method}_mach"].astype(float)
    e = np.linalg.norm(t - p, axis=1) / np.linalg.norm(t, axis=1)
    out = []
    for m in (M < 0.8, (M >= 0.8) & (M < 1), M >= 1):
        i = np.where(m)[0]
        out.append(i[np.argsort(e[i])[len(i) // 2]])
    return out


def _label(z, i):
    M, a, Re = z["X"][i]
    return f"$M_\\infty$={M:.2f}, $\\alpha$={a:.1f}$^\\circ$"


def fig_cfd_fields(z, tri, cases):
    """CFD Mach fields in the three regimes, sonic line in black"""
    fig, ax = plt.subplots(1, 3, figsize=(TWO, 1.75))
    for k, i in enumerate(cases):
        cs = _mach(ax[k], tri, z["cfd_mach"][i])
        _frame(ax[k], _label(z, i))
        panel(ax[k], "abc"[k])
    cb = fig.colorbar(cs, ax=ax, fraction=0.025, pad=0.01, ticks=[0, 0.4, 0.8, 1.2, 1.6])
    cb.set_label("$M$")
    return save(fig, "fig25_cfd_fields")


def fig_rom_fields(z, tri, cases):
    """rows: regimes; columns: CFD and three field ROMs (Mach, sonic line in black)"""
    fig, ax = plt.subplots(3, 4, figsize=(TWO, 3.6))
    for r, i in enumerate(cases):
        cs = _mach(ax[r, 0], tri, z["cfd_mach"][i])
        _frame(ax[r, 0], "CFD (SU2)" if r == 0 else None)
        for c, (key, lab) in enumerate(ROMS, start=1):
            _mach(ax[r, c], tri, z[f"{key}_mach"][i])
            _frame(ax[r, c], lab if r == 0 else None)
        ax[r, 0].set_ylabel(_label(z, i), fontsize=7)
    for k, a in enumerate(ax.flat):
        panel(a, "abcdefghijkl"[k], x=0.02, y=0.98, va="top", ha="left", fontsize=7, zorder=5,
              bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
    fig.subplots_adjust(wspace=0.04, hspace=0.12, right=0.9)
    cb = fig.colorbar(cs, cax=fig.add_axes([0.915, 0.15, 0.015, 0.7]), ticks=[0, 0.4, 0.8, 1.2, 1.6])
    cb.set_label("$M$")
    return save(fig, "fig26_rom_fields")


def fig_error_fields(z, tri, cases, vmax=0.15):
    """|M_ROM - M_CFD| for the same cases and ROMs"""
    fig, ax = plt.subplots(3, 3, figsize=(TWO * 0.8, 3.6))
    lev = np.linspace(0, vmax, 31)
    for r, i in enumerate(cases):
        t = z["cfd_mach"][i].astype(float)
        for c, (key, lab) in enumerate(ROMS):
            e = np.abs(z[f"{key}_mach"][i].astype(float) - t)
            cs = ax[r, c].tricontourf(tri, e, levels=lev, cmap="magma_r", extend="max")
            ax[r, c].tricontour(tri, t, levels=[1.0], colors="#2a78d6", linewidths=0.5)
            _frame(ax[r, c], lab if r == 0 else None)
        ax[r, 0].set_ylabel(_label(z, i), fontsize=7)
    for k, a in enumerate(ax.flat):
        panel(a, "abcdefghi"[k], x=0.02, y=0.98, va="top", ha="left", fontsize=7, zorder=5,
              bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8))
    fig.subplots_adjust(wspace=0.04, hspace=0.12, right=0.88)
    cb = fig.colorbar(cs, cax=fig.add_axes([0.895, 0.15, 0.018, 0.7]))
    cb.set_label("$|M_{\\mathrm{ROM}}-M_{\\mathrm{CFD}}|$")
    return save(fig, "fig27_error_fields")


def table_fields():
    s = pd.read_csv(E22 / "summary.csv")
    names = {"AE+MLP | decoder": "AE + MLP", "Direct MLP": "Direct MLP",
             "ISOMAP+MLP | Convex, lifted from the surface ROM": "ISOMAP + convex (lifted)",
             "POD+MLP": "POD + MLP", "POD+Kriging": "POD + Kriging", "ceiling | POD projection": "POD projection (best possible)"}
    rows = [["Method", "Mach, all", "Mach, 0.8–1.0", "Cp, all", "Cp, 0.8–1.0", "nodes with M < 0"]]
    for k, lab in names.items():
        q = s[s.method == k].set_index("test")
        if not len(q):
            continue
        rows.append([lab, f"{q.loc['all', 'mach_median']:.2f}", f"{q.loc['0.8<=M<1', 'mach_median']:.2f}",
                     f"{q.loc['all', 'cp_median']:.2f}", f"{q.loc['0.8<=M<1', 'cp_median']:.2f}",
                     f"{int(q.loc['all', 'mach_negative_nodes'])}"])
    return rows


def build(path=None):
    z, tri = load(path)
    cases = picks(z)
    return [fig_cfd_fields(z, tri, cases), fig_rom_fields(z, tri, cases), fig_error_fields(z, tri, cases)]
