"""CFD side of the paper: setup, data set, mesh study, convergence and Case 9 validation."""
import csv
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config, data
from ..vtu import read_vtu
from .style import CFD, FINAL, OLD, GREY, SET_COLOURS, save, write_table, surface_lines

CFD_DIR = config.ROOT / "cfd"
V2 = config.DATA / "v2"
SET_NAMES = {"base_train": "Base (train)", "base_test": "Base (test)", "tra300": "Transonic-Re",
             "sup297": "Supersonic", "validation": "Case 9 (validation)"}


def _cases():
    f = V2 / "cases.csv"
    return pd.read_csv(f) if f.exists() else None


def table_setup():
    rows = [("Solver", "SU2 8.3.0, steady compressible RANS"),
            ("Turbulence model", "Spalart-Allmaras"),
            ("Convective scheme", "JST (0.5, 0.02)"),
            ("Time integration", "Euler implicit, adaptive CFL 10 (0.5-100)"),
            ("Linear solver", "FGMRES + ILU, tolerance 1e-6"),
            ("Gradients", "weighted least squares"),
            ("Wall / far field", "adiabatic no-slip / characteristic far field at 50 c"),
            ("Free stream", "T = 288.15 K, Reynolds number based on chord"),
            ("Mesh", "hybrid, 44,341 points, 451 surface nodes, first cell 2e-6 c (y+ < 1)"),
            ("Stopping", "CL and CD change < 1e-6 over 200 iterations (cap 10,000)")]
    write_table(pd.DataFrame(rows, columns=["Item", "Setting"]), "cfd_setup", "CFD set-up used for every case.")


def _minutes(q):
    t = q["wall_time_s"].dropna() if "wall_time_s" in q else []
    return f"{t.median() / 60:.1f}" if len(t) else "-"


def table_dataset():
    c = _cases()
    if c is None:
        return
    rows = []
    for s in ("base_train", "base_test", "tra300", "sup297", "validation"):
        q = c[c.set == s]
        if not len(q):
            continue
        rng = lambda col, f="{:.2f}": f"{f.format(q[col].min())}-{f.format(q[col].max())}"
        rows.append([SET_NAMES[s], len(q), rng("Mach"), rng("AOA"), rng("Re", "{:.2e}").replace("e+06", "e6"),
                     int((q.status == "clean").sum()), int(q.iters.median()), f"{q.yplus_max.max():.2f}",
                     _minutes(q)])
    cols = ["Set", "Cases", "Mach", "AoA (deg)", "Re", "Clean", "Median iterations", "Max y+", "Median time (min, 1 core)"]
    write_table(pd.DataFrame(rows, columns=cols), "dataset", "RANS data set (fine mesh, converged).")


def fig_coverage():
    c = _cases()
    if c is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for s, g in c.groupby("set"):
        kw = dict(s=7, color=SET_COLOURS[s], label=SET_NAMES[s], alpha=0.85)
        if s == "validation":
            kw.update(marker="*", s=90)
        ax[0].scatter(g.Mach, g.AOA, **kw)
        ax[1].scatter(g.Mach, g.Re / 1e6, **kw)
    ax[0].set(xlabel="Mach", ylabel="AoA (deg)")
    ax[1].set(xlabel="Mach", ylabel=r"Re ($\times 10^6$)")
    ax[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "dataset_coverage")


def fig_convergence():
    c, f = _cases(), V2 / "history.npz"
    if c is None or not f.exists():
        return
    h = np.load(f)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for s, mk in (("base_train", 0.7), ("tra300", 0.95), ("sup297", 1.15)):
        q = c[c.set == s]
        if not len(q):
            continue
        cid = q.iloc[np.argmin(abs(q.Mach - mk))].id
        t = h[f"{cid:04d}"]
        lab = f"M = {q[q.id == cid].Mach.iloc[0]:.2f}"
        ax[0].plot(t[:, 0], t[:, 3], lw=1, label=lab)
        ax[1].plot(t[:, 0], t[:, 1] / t[-1, 1], lw=1, label=lab)
    ax[0].set(xlabel="iteration", ylabel=r"log$_{10}$ rms($\rho$)")
    ax[1].set(xlabel="iteration", ylabel=r"$C_L / C_{L,\mathrm{final}}$", ylim=(0.8, 1.2))
    ax[0].legend(fontsize=7)
    ax[2].hist(c.iters, bins=30, color=GREY)
    ax[2].set(xlabel="iterations to converge", ylabel="cases")
    save(fig, "convergence")


def fig_yplus():
    c = _cases()
    if c is None:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.hist(c.yplus_max, bins=30, color=GREY)
    ax.axvline(1, color=CFD, lw=1)
    ax.set(xlabel="maximum wall y+ per case", ylabel="cases")
    save(fig, "yplus")


# ---------------- mesh study ----------------

def _mesh_run(mesh, case):
    d = CFD_DIR / "mesh_study" / "runs" / mesh / case
    v = read_vtu(str(d / "surface_flow.vtu"))
    xy = v["Points"][:, :2].astype(float)
    ref = data.surface_xy()
    idx = np.array([int(np.argmin(np.hypot(*(xy - p).T))) for p in ref])
    cf = np.linalg.norm(v["Skin_Friction_Coefficient"][idx, :2], axis=1)
    return v["Pressure_Coefficient"][idx], cf


def table_mesh_study():
    f = CFD_DIR / "mesh_study" / "summary.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    s["case"] = s.case.astype(str).str.replace("case9", "Case 9")
    out = pd.DataFrame({
        "Case": s.case, "Mach": s.mach.round(3), "AoA": s.aoa.round(2),
        "CL old": s.CL_old.round(3), "CL fine": s.CL_fine.round(3),
        "CD old": s.CD_old.round(4), "CD fine": s.CD_fine.round(4),
        "max y+ old": s.yplus_max_old.round(1), "max y+ fine": s.yplus_max_fine.round(2),
        "Cp change (%)": s.cp_diff_old_vs_fine.round(1), "Cf change (%)": s.cf_diff_old_vs_fine.round(1)})
    write_table(out, "mesh_study", "Original mesh vs fine mesh, both run to convergence.")


def fig_mesh_study(cases=("case9", "1065")):
    if not (CFD_DIR / "mesh_study" / "runs").exists():
        return
    xy, sides = data.surface_xy(), data.surface_sides()
    info = {r["case"]: r for r in csv.DictReader(open(CFD_DIR / "mesh_study" / "cases.csv"))}
    fig, ax = plt.subplots(2, len(cases), figsize=(7.2, 5.0), sharex=True)
    for j, cid in enumerate(cases):
        for mesh, col, lab in (("old", OLD, "original mesh (y+ ~ 30)"), ("fine", FINAL, "fine mesh (y+ < 1)")):
            cp, cf = _mesh_run(mesh, cid)
            surface_lines(ax[0, j], xy, cp, sides, color=col, lw=1.3, label=lab)
            surface_lines(ax[1, j], xy, cf, sides, color=col, lw=1.3)
        r = info[cid]
        ttl = "Case 9" if cid == "case9" else f"case {cid}"
        ax[0, j].set_title(f"({'ab'[j]}) {ttl}: M = {float(r['mach']):.3f}, α = {float(r['aoa']):.2f}°", fontsize=9)
        ax[0, j].invert_yaxis()
        ax[0, j].set_ylabel("$C_p$")
        ax[1, j].set(xlabel="$x/c$", ylabel="$|C_f|$")
    ax[0, 0].legend(fontsize=7)
    save(fig, "mesh_study")


# ---------------- Case 9 validation ----------------

def read_experiment(path):
    """(x/c, Cp) from the NPARC .gen file. The file stores -Cp (suction positive), so the sign is flipped."""
    pts = []
    for line in open(path, errors="ignore"):
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
        if len(nums) == 2 and not re.search(r"[a-df-zA-DF-Z]", line):
            pts.append([float(n) for n in nums])
    pts = np.array(pts)
    pts[:, 1] *= -1
    return pts


def fig_validation():
    c = _cases()
    if c is None or not (c.set == "validation").any():
        return
    case = data.validation_case9()
    xy, sides = data.surface_xy(), data.surface_sides()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    surface_lines(ax, xy, case.cp[0], sides, color=FINAL, lw=1.4, label="SU2 RANS-SA, fine mesh")
    wind = CFD_DIR / "experiment" / "cp.wind.gen"        # NASA WIND code, SA model (NPARC archive), same file format
    if wind.exists():
        w = read_experiment(wind)
        ax.plot(w[:, 0], w[:, 1], color=GREY, lw=1.1, ls="--", label="NASA WIND, SA (NPARC archive)")
    exp = CFD_DIR / "experiment" / "cp.exp.gen"
    if exp.exists():
        e = read_experiment(exp)
        ax.plot(e[:, 0], e[:, 1], "o", ms=3.2, mfc="none", color=CFD, label="experiment, Cook et al. (1979)")
    ax.invert_yaxis()
    ax.set(xlabel="$x/c$", ylabel="$C_p$", title="RAE2822 Case 9: M = 0.729, α = 2.31°, Re = 6.5×10$^6$")
    ax.title.set_fontsize(8.5)
    ax.legend(fontsize=7)
    save(fig, "validation_case9")
    r = c[c.set == "validation"].iloc[0]
    rows = [["CL", f"{r.CL:.3f}", "0.743"], ["CD", f"{r.CD:.4f}", "0.0127"]]
    write_table(pd.DataFrame(rows, columns=["", "SU2 (fine mesh)", "Experiment"]), "validation_case9",
                "Case 9 forces. Experimental values from Cook et al. (1979), as quoted in the NPARC archive; check before use.")


# ---------------- verification: grid convergence and far field ----------------

def table_verification():
    d = CFD_DIR / "vv" / "results"
    g = d / "gci.csv"
    if g.exists():
        t = pd.read_csv(g)
        out = pd.DataFrame({"Case": t.case, "Quantity": t.quantity,
                            "Coarse L1": t.L1.round(4), "Medium L2 (used)": t.L2.round(4), "Fine L3": t.L3.round(4),
                            "Observed order p": t.p.round(2), "Extrapolated": t.extrapolated.round(4),
                            "GCI of L2 (%)": t.GCI_production_pct.round(2)})
        write_table(out, "grid_convergence", "Grid-convergence index (Celik et al. 2008) on three similar grids, refinement ratio 1.5.")
    f = d / "farfield.csv"
    if f.exists():
        t = pd.read_csv(f)
        write_table(t.round(5), "farfield", "Far-field distance check on the production grid: 50 vs 100 chords.")
    if d.exists():                       # figures made by cfd/vv/tools/gci.py, copied next to the others
        fig_dir = config.ROOT / "publication" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for png in d.glob("*.png"):
            (fig_dir / f"vv_{png.name}").write_bytes(png.read_bytes())


def build():
    table_setup()
    table_dataset()
    fig_coverage()
    fig_convergence()
    fig_yplus()
    table_mesh_study()
    fig_mesh_study()
    fig_validation()
    table_verification()
