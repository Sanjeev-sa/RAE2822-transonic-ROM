"""ROM side of the paper: accuracy tables over seeds, input-selection CV, Cp/Cf comparison and error vs Mach."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import config, data
from ..metrics import rel_l2
from .style import CFD, FINAL, ISOMAP, KRIG, GREY, save, write_table, surface_lines

R = config.RESULTS
JOINT = ["e14_global", "e18_e14_global_s1", "e18_e14_global_s2"]          # all three inputs for both outputs
SPLIT = ["e19_split_pool_s0", "e19_split_pool_s1", "e19_split_pool_s2"]  # Cp from (M, AoA), Cf from (M, AoA, Re)

METHODS = [  # (result-folder group, method name in summary.csv, label in the paper)
    (SPLIT, "SPLIT AE+MLP | decoder", "AE + MLP, output-specific inputs (proposed)"),
    (SPLIT, "SPLIT POD+MLP", "POD + MLP, output-specific inputs"),
    (JOINT, "AE+MLP | decoder", "AE + MLP"),
    (JOINT, "POD+MLP", "POD + MLP"),
    (JOINT, "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)", "ISOMAP + MLP + convex back-map"),
    (JOINT, "ISOMAP+MLP | Mufti (affine, Eq. 6-8)", "ISOMAP + MLP + affine back-map (Mufti et al.)"),
    (JOINT, "ISOMAP+MLP | KNN (inverse distance, k by CV)", "ISOMAP + MLP + KNN back-map"),
    (JOINT, "POD+Kriging", "POD + Kriging"),
]
METRICS = {"cp_median": "Cp error (%)", "cf_median": "Cf error (%)", "CD_counts_median": "CD error (counts)",
           "loc_err_chord_pct_median": "Shock position error (% c)", "detect_rate": "Shocks detected"}


def _summaries(folders):
    out = []
    for f in folders:
        p = R / f / "summary.csv"
        if p.exists():
            out.append(pd.read_csv(p).assign(run=f))
    return pd.concat(out) if out else None


def seed_stats(test="all"):
    """mean and std over seeds of every metric, one row per method."""
    rows = []
    for folders, method, label in METHODS:
        s = _summaries(folders)
        if s is None:
            continue
        q = s[(s.test == test) & (s.method == method)]
        if not len(q):
            continue
        r = {"Method": label, "seeds": len(q)}
        for k in METRICS:
            r[k], r[k + "_std"] = q[k].mean(), q[k].std(ddof=1) if len(q) > 1 else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def _pm(m, s, fmt):
    return f"{fmt.format(m)} ± {fmt.format(s)}"


def table_accuracy():
    st = seed_stats()
    if st.empty:
        return
    t = pd.DataFrame({"Method": st.Method,
                      "Cp error (%)": [_pm(m, s, "{:.2f}") for m, s in zip(st.cp_median, st.cp_median_std)],
                      "Cf error (%)": [_pm(m, s, "{:.2f}") for m, s in zip(st.cf_median, st.cf_median_std)],
                      "CD error (counts)": [f"{v:.1f}" for v in st.CD_counts_median],
                      "Shock position (% c)": [f"{v:.2f}" for v in st.loc_err_chord_pct_median],
                      "Shocks detected": [f"{100 * v:.0f}%" for v in st.detect_rate]})
    write_table(t, "accuracy", "Test-set accuracy, median over 160 test cases, mean ± std over 3 network seeds.")


def table_bands():
    rows = []
    for test in ("M<0.8", "0.8<=M<1", "M>=1"):
        st = seed_stats(test)
        for r in st.itertuples():
            rows.append([test, r.Method, f"{r.cp_median:.2f}", f"{r.cf_median:.2f}", f"{100 * r.detect_rate:.0f}%"])
    if rows:
        write_table(pd.DataFrame(rows, columns=["Mach band", "Method", "Cp error (%)", "Cf error (%)",
                                                "Shocks detected"]),
                    "accuracy_by_mach", "Accuracy per Mach band (mean over seeds).")


def table_input_cv():
    f = R / "e20_input_selection" / "cv_mean.csv"
    if not f.exists():
        return
    cv = pd.read_csv(f, header=[0, 1], index_col=[0, 1])
    cv.columns = [f"{a} | {b}" for a, b in cv.columns]
    cv = cv.reset_index()
    cv.columns = ["Route", "Mach band"] + list(cv.columns[2:])
    write_table(cv.round(2), "input_selection_cv",
                "Five-fold cross-validation on the training cases: median error with and without Re as an input.")


def fig_seed_dumbbell():
    st = seed_stats()
    if st.empty:
        return
    st = st.sort_values("cp_median", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    y = np.arange(len(st))
    ax.errorbar(st.cp_median, y, xerr=st.cp_median_std, fmt="o", color=FINAL, ms=4, capsize=2, label="$C_p$")
    ax.errorbar(st.cf_median, y, xerr=st.cf_median_std, fmt="s", color=ISOMAP, ms=4, capsize=2, label="$C_f$")
    ax.set_yticks(y, st.Method, fontsize=7.5)
    ax.set_xlabel("median relative L2 error (%), mean ± std over 3 seeds")
    ax.legend(fontsize=7)
    save(fig, "accuracy_methods")


def _pred(folder, key, tag="all"):
    f = R / folder / f"pred_{tag}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    k = key.replace(" ", "").replace("|", "__")
    return z[k] if k in z.files else None


def fig_cp_cf_examples():
    _, test = data.re_varied_pool()
    fin = _pred(SPLIT[0], "SPLIT AE+MLP | decoder")
    if fin is None:
        return
    n = test.cp.shape[1]
    models = [("CFD (SU2, RANS-SA)", None, CFD, "-", 1.8),
              ("Proposed ROM (AE, output-specific inputs)", fin, FINAL, "-", 1.4),
              ("ISOMAP + MLP + affine back-map", _pred(JOINT[0], "ISOMAP+MLP | Mufti (affine, Eq. 6-8)"), ISOMAP, "--", 1.2),
              ("POD + Kriging", _pred(JOINT[0], "POD+Kriging"), KRIG, ":", 1.5)]
    err, M = rel_l2(test.cp, fin[:, :n]), test.X[:, 0]

    def median_case(mask):
        idx = np.where(mask)[0]
        return idx[np.argsort(err[idx])[len(idx) // 2]]

    picks = [median_case((M >= 0.8) & (M < 1.0)), median_case(M >= 1.0)]
    xy, sides = data.surface_xy(), data.surface_sides()
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True)
    for j, i in enumerate(picks):
        for name, P, c, ls, lw in models:
            if P is None and name != models[0][0]:
                continue
            cp = test.cp[i] if P is None else P[i, :n]
            cf = test.cf[i] if P is None else P[i, n:]
            surface_lines(ax[0, j], xy, cp, sides, color=c, ls=ls, lw=lw, label=name)
            surface_lines(ax[1, j], xy, cf, sides, color=c, ls=ls, lw=lw)
        Mi, ai, Re = test.X[i]
        ax[0, j].set_title(f"({'ab'[j]}) M = {Mi:.3f}, α = {ai:.2f}°, Re = {Re / 1e6:.2f}×10$^6$", fontsize=9)
        ax[0, j].invert_yaxis()
        ax[0, j].set_ylabel("$C_p$")
        ax[1, j].set(xlabel="$x/c$", ylabel="$|C_f|$")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "cp_cf_examples")


def fig_error_vs_mach():
    p = _summaries([SPLIT[0]])
    f = R / SPLIT[0] / "per_case.csv"
    g = R / JOINT[0] / "per_case.csv"
    if p is None or not f.exists() or not g.exists():
        return
    a, b = pd.read_csv(f), pd.read_csv(g)
    a, b = a[a.test == "all"], b[b.test == "all"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for df, m, c, mk, lab in ((b, "POD+Kriging", KRIG, "^", "POD + Kriging"),
                              (b, "ISOMAP+MLP | Mufti (affine, Eq. 6-8)", ISOMAP, "x", "ISOMAP + affine back-map"),
                              (a, "SPLIT AE+MLP | decoder", FINAL, "o", "proposed")):
        q = df[df.method == m]
        ax.scatter(q.Mach, q.err_cp, s=10, marker=mk, color=c, label=lab, alpha=0.8)
    ax.set_yscale("log")
    ax.set(xlabel="Mach", ylabel="Cp error per test case (%)")
    ax.legend(fontsize=7)
    save(fig, "error_vs_mach")


def build():
    table_accuracy()
    table_bands()
    table_input_cv()
    fig_seed_dumbbell()
    fig_cp_cf_examples()
    fig_error_vs_mach()
