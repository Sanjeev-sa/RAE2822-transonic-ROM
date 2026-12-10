"""Every table of the review deck, read from the result files and written to publication/pof/tables.json.
Numbers are formatted here once, so the deck and the manuscript quote the same values."""
import json
import os

import numpy as np
import pandas as pd

os.environ.setdefault("RAE_DATA", "v2")
from rae_rom import config  # noqa: E402
from rae_rom.paper import rom  # noqa: E402

TAB = config.ROOT / "publication" / "tables"
R2 = config.ROOT / "results_v2"
REPORT = config.ROOT.parent / "report" / "tools"
OUT = config.ROOT / "publication" / "pof" / "tables.json"


def rows(df):
    return [list(map(str, df.columns))] + [[str(v) for v in r] for r in df.itertuples(index=False)]


def gci():
    g = pd.read_csv(REPORT / "gci.csv")
    names = {"case9": "Case 9 (M 0.729)", "0154": "M 0.672, α 4.9°", "1045": "M 1.157", "1065": "M 0.860 (two shocks)"}
    out = [["Case", "Quantity", "L1 (26,540)", "L2 (58,901) used", "L3 (131,144)", "Observed p", "Extrapolated", "GCI of L2 (%)"]]
    for case in ("case9", "0154", "1045", "1065"):
        for q in ("CL", "CD"):
            r = g[(g.case == case) & (g.quantity == q)].iloc[0]
            f = "{:.4f}" if q == "CL" else "{:.5f}"
            if case == "1065":
                out.append([names[case], q, f.format(r.L1), f.format(r.L2), f.format(r.L3), "–", "–", "not asymptotic"])
            else:
                out.append([names[case], q, f.format(r.L1), f.format(r.L2), f.format(r.L3), f"{r.p:.2f}",
                            f.format(r.extrapolated), f"{r.GCI_production_pct:.2f}"])
    return out


def farfield():
    f = pd.read_csv(REPORT / "farfield.csv")
    out = [["Case", "CL, R = 50c", "CL, R = 100c", "ΔCL (%)", "CD, R = 50c", "CD, R = 100c", "ΔCD (counts)"]]
    for r in f.itertuples():
        out.append(["Case 9" if r.case == "case9" else "M 0.860 (two shocks)", f"{r.CL_R50:.4f}", f"{r.CL_R100:.4f}",
                    f"{r.CL_change_pct:.1f}", f"{r.CD_R50:.5f}", f"{r.CD_R100:.5f}", f"{r.CD_change_counts:+.1f}"])
    return out


def accuracy():
    a = pd.read_csv(TAB / "accuracy.csv")
    a.loc[a.Method.isin(["Regime-local POD + Kriging", "POD + Kriging"]), "Cp error (%)"] = \
        a["Cp error (%)"].str.replace(" ± 0.00", "")
    a.loc[a.Method.isin(["Regime-local POD + Kriging", "POD + Kriging"]), "Cf error (%)"] = \
        a["Cf error (%)"].str.replace(" ± 0.00", "")
    return rows(a)


def bands():
    b = pd.read_csv(TAB / "accuracy_by_mach.csv")
    order = list(dict.fromkeys(b.Method))
    out = [["Method", "Cp, M<0.8", "Cp, 0.8–1.0", "Cp, M≥1", "Cf, M<0.8", "Cf, 0.8–1.0", "Cf, M≥1", "Shocks found, 0.8–1.0"]]
    for m in order:
        q = b[b.Method == m].set_index("Mach band")
        out.append([m] + [f"{q.loc[k, 'Cp error (%)']:.2f}" for k in ("M<0.8", "0.8<=M<1", "M>=1")]
                   + [f"{q.loc[k, 'Cf error (%)']:.2f}" for k in ("M<0.8", "0.8<=M<1", "M>=1")]
                   + [q.loc["0.8<=M<1", "Shocks detected"]])
    return out


def loads():
    phys = pd.read_csv(R2 / "e17_forces_physics" / "physics_consistency.csv")
    phys = phys[phys.split == "all"]
    items = [("AE + MLP", rom.JOINT, "AE+MLP | decoder", "AE+MLP__decoder"),
             ("Direct MLP", rom.DIRECT, "Direct MLP", "DirectMLP"),
             ("ISOMAP + convex back-map", rom.JOINT, "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)", "ISOMAP+MLP__Convex(Eq.7withw>=0)"),
             ("ISOMAP + affine back-map", rom.JOINT, "ISOMAP+MLP | Mufti (affine, Eq. 6-8)", "ISOMAP+MLP__Mufti(affine,Eq.6-8)"),
             ("ISOMAP + KNN back-map", rom.JOINT, "ISOMAP+MLP | KNN (inverse distance, k by CV)", "ISOMAP+MLP__KNN(inversedistance,kbyCV)"),
             ("POD + MLP", rom.JOINT, "POD+MLP", "POD+MLP"),
             ("POD + Kriging", rom.JOINT, "POD+Kriging", "POD+Kriging")]
    out = [["Method", "|ΔCL| median", "|ΔCD| median (counts)", "|ΔCM| median", "nodes with Cf < 0", "nodes with Cp below vacuum"]]
    for lab, folders, m, key in items:
        s = pd.concat([pd.read_csv(R2 / f / "summary.csv") for f in folders])
        s = s[(s.test == "all") & (s.method == m)]
        p = phys[(phys.source.isin(folders)) & (phys.method == key)]
        out.append([lab, f"{s.CL_abs_median.mean():.4f}", f"{s.CD_counts_median.mean():.1f}", f"{s.CM_abs_median.mean():.4f}",
                    f"{p.cf_negative.mean():.0f}", f"{p.vacuum_violations.mean():.0f}"])
    d = pd.read_csv(R2 / "e17_forces_physics" / "direct_forces.csv")
    d = d[d.split == "all"]
    for r in d.itertuples():
        out.append([f"{r.method} on (CL, CD, CM) only", f"{r.CL_abs_median:.4f}", f"{r.CD_counts_median:.2f}",
                    f"{r.CM_abs_median:.5f}", "no surface", "no surface"])
    return out


def ceiling():
    out = [["Latent route", "Best possible Cp (%)", "Actual Cp (%)", "Best possible Cf (%)", "Actual Cf (%)"]]
    s = pd.concat([pd.read_csv(R2 / f / "summary.csv") for f in rom.JOINT])
    s = s[s.test == "all"]
    for lab, c, a in (("POD (15 modes)", "ceiling | POD projection", "POD+MLP"),
                      ("ISOMAP + KNN", "ceiling | KNN (inverse distance, k by CV)", "ISOMAP+MLP | KNN (inverse distance, k by CV)"),
                      ("ISOMAP + affine", "ceiling | Mufti (affine, Eq. 6-8)", "ISOMAP+MLP | Mufti (affine, Eq. 6-8)"),
                      ("ISOMAP + convex", "ceiling | Convex (Eq. 7 with w >= 0)", "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)"),
                      ("Autoencoder", "ceiling | decoder", "AE+MLP | decoder")):
        g = lambda m, k: s[s.method == m][k].mean()
        out.append([lab, f"{g(c, 'cp_median'):.2f}", f"{g(a, 'cp_median'):.2f}", f"{g(c, 'cf_median'):.2f}", f"{g(a, 'cf_median'):.2f}"])
    return out


def input_cv():
    t = pd.read_csv(TAB / "input_selection_cv.csv")
    out = [["Route", "Mach band", "Cp: (M, α)", "Cp: (M, α, Re)", "Cf: (M, α)", "Cf: (M, α, Re)"]]
    for r in t.itertuples(index=False):
        out.append([r[0], r[1]] + [f"{v:.2f}" for v in r[2:]])
    return out


def cost():
    c = pd.read_csv(config.DATA / "v2" / "all_cases_summary.csv")
    info = json.loads((R2 / "e14_global" / "model_info.json").read_text())
    return [["Item", "Value", "Note"],
            ["RANS solve, one case", f"{c.wall_time_s.median() / 60:.1f} min (median)", "one core, SU2 8.3, fine mesh"],
            ["Whole database", f"{c.wall_time_s.sum() / 3600:.0f} CPU-hours", f"{len(c)} cases incl. Case 9"],
            ["ROM training, all routes", f"{info['fit_seconds'] / 60:.0f} min", "one 56-core node, POD + ISOMAP + AE + 5 MLPs"],
            ["ROM evaluation, one case", "< 1 ms (to be timed)", "forward pass of 3→5×500→10 MLP + decoder"]]


def hyper():
    return [["Component", "Setting"],
            ["Snapshot", "[Cp/σp, Cf/σf] at 451 nodes → 902 values; σ = global std of each field"],
            ["Split", "640 train / 160 test, Re-varied sets (base 500 + transonic-Re 300); same split for every model"],
            ["POD", "15 modes (97.1 % energy of the training snapshots)"],
            ["ISOMAP", "k = 10 neighbours, d = 10; back-map neighbours by 5-fold CV (convex k = 10, affine k = 5, KNN k = 4)"],
            ["Affine back-map", "Mufti et al. Eq. 6–8: ε = 0.1, γ = 4"],
            ["Convex back-map", "same objective, w ≥ 0 and Σw = 1 (NNLS)"],
            ["Autoencoder", "902–512–256–64–10–64–256–512–902, ReLU, linear bottleneck"],
            ["Regression MLP", "3 → 5 × 500 → 10, ReLU; inputs and codes standardised"],
            ["Direct MLP", "3 → 5 × 500 → 902, ReLU"],
            ["Training", "Adam, lr 1e-3, cosine decay, batch 32, 3000 epochs, weight decay 1e-6"],
            ["Kriging", "Gaussian process, anisotropic RBF + white-noise kernel, (M, α, Re) → 15 POD coefficients"],
            ["Seeds", "3 network seeds (0, 1, 2); mean ± sample std reported"]]


def main():
    t = {"cfd_setup": rows(pd.read_csv(TAB / "cfd_setup.csv")), "dataset": rows(pd.read_csv(TAB / "dataset.csv")),
         "mesh_study": rows(pd.read_csv(TAB / "mesh_study.csv")), "gci": gci(), "farfield": farfield(),
         "validation": [["", "Present SU2 (L2 grid)", "Experiment†"], ["CL", "0.726", "0.743"], ["CD", "0.0131", "0.0127"]],
         "hyper": hyper(), "accuracy": accuracy(), "bands": bands(), "loads": loads(), "ceiling": ceiling(),
         "input_cv": input_cv(), "cost": cost()}
    OUT.write_text(json.dumps(t, indent=1, ensure_ascii=False))
    for k, v in t.items():
        print(k, len(v) - 1, "rows")


if __name__ == "__main__":
    main()
