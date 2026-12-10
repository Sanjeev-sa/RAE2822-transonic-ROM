"""Error measures used as the main results of this work.

field  : per-case relative L2 error of Cp and Cf (median, mean, 90th percentile) and global R2
shock  : detection rate (a missed shock is counted, not dropped), false alarms, location error in % chord,
         jump (strength) error, and the Cp error inside a +-SHOCK_BAND window around the true shock
weighted: gradient-weighted relative error, weight 1 + |dCp/ds| / max|dCp/ds| of the true field, so that
         errors at shocks and suction peaks count more than errors in smooth regions
"""
import numpy as np

from . import config
from .shock import detect, upper_surface


def rel_l2(true, pred):
    return 100 * np.linalg.norm(true - pred, axis=1) / np.linalg.norm(true, axis=1)


def r2(true, pred):
    return 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def gradient_weights(cp, xy):
    """Weight per node from the true Cp gradient along each surface."""
    from .data import surface_sides
    w = np.ones_like(cp)
    for idx in surface_sides():
        g = np.abs(np.gradient(cp[:, idx], xy[idx, 0], axis=1))
        w[:, idx] = g
    w = w / w.max(axis=1, keepdims=True)
    return 1 + w


def weighted_rel(true, pred, w):
    return 100 * np.sqrt((w * (true - pred) ** 2).sum(1) / (w * true ** 2).sum(1))


def shock_table(cp_true, cp_pred, mach, xy):
    up, x = upper_surface(xy)
    t = [detect(c, m, up, x) for c, m in zip(cp_true, mach)]
    p = [detect(c, m, up, x) for c, m in zip(cp_pred, mach)]
    has_t = np.array([a[0] for a in t])
    has_p = np.array([a[0] for a in p])
    both = has_t & has_p
    out = dict(n_shock=int(has_t.sum()), detected=int(both.sum()),
               detect_rate=float(both.sum() / max(has_t.sum(), 1)),
               false_alarm=int((has_p & ~has_t).sum()))
    if both.any():
        dx = np.array([abs(p[i][1] - t[i][1]) for i in np.where(both)[0]])
        dj = np.array([abs(p[i][2] - t[i][2]) / t[i][2] for i in np.where(both)[0]])
        out.update(loc_err_chord_pct_median=100 * float(np.median(dx)), loc_err_chord_pct_mean=100 * float(dx.mean()),
                   jump_err_pct_median=100 * float(np.median(dj)))
    # Cp error in a window around the true shock (all true-shock cases, detected or not)
    band = []
    for i in np.where(has_t)[0]:
        win = up[np.abs(x - t[i][1]) <= config.SHOCK_BAND]
        band.append(100 * np.linalg.norm(cp_true[i, win] - cp_pred[i, win]) / np.linalg.norm(cp_true[i, win]))
    if band:
        out["shock_band_err_pct_median"] = float(np.median(band))
    return out, has_t


def field_table(cp_t, cp_p, cf_t, cf_p, xy):
    e_cp, e_cf = rel_l2(cp_t, cp_p), rel_l2(cf_t, cf_p)
    e_w = weighted_rel(cp_t, cp_p, gradient_weights(cp_t, xy))
    return dict(cp_median=float(np.median(e_cp)), cp_mean=float(e_cp.mean()), cp_p90=float(np.percentile(e_cp, 90)),
                cf_median=float(np.median(e_cf)), cf_mean=float(e_cf.mean()),
                cp_weighted_median=float(np.median(e_w)), cp_R2=float(r2(cp_t, cp_p)), cf_R2=float(r2(cf_t, cf_p))), e_cp, e_cf
