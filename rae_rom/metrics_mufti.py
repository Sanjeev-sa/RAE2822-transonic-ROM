"""Error measures exactly as defined by Mufti, Perron & Mavris (arXiv 2412.12088), Eq. 9-14.

    E      = sqrt( 1/n sum ||y_i - y~_i||^2 )                                         (9)
    E^     = E / sqrt( 1/n sum ||y_i - y_bar||^2 )                                    (10)
    shock start / end: first index where (dCp/dx)/(dCp/dx)_max rises above / falls below 0.1   (11, 13)
    E^_sl  = mean |x_s - x~_s| / |x_s|                                                (12)
    E^_ss  = mean |dCp - dCp~| / |dCp|,   dCp = |Cp(x_s) - Cp(x_e)|                    (14)

Cases without a shock are excluded from (12) and (14), as in the paper. Which cases "have a shock"
is decided with our detector (the paper does not state its rule). The literal Eq. 11 always finds a
location in the prediction, so these two numbers cannot show a missed shock.
"""
import numpy as np

from .shock import detect_literal, upper_surface


def field_error(true, pred):
    E = np.sqrt((np.linalg.norm(true - pred, axis=1) ** 2).mean())
    ref = np.sqrt((np.linalg.norm(true - true.mean(0), axis=1) ** 2).mean())
    return float(E), float(100 * E / ref)


def shock_errors(cp_true, cp_pred, has_shock, xy):
    up, x = upper_surface(xy)
    sl, ss = [], []
    for i in np.where(has_shock)[0]:
        xs, js = detect_literal(cp_true[i], up, x)
        xp, jp = detect_literal(cp_pred[i], up, x)
        sl.append(abs(xs - xp) / abs(xs))
        ss.append(abs(js - jp) / js)
    if not sl:
        return dict(mufti_E_sl_pct=np.nan, mufti_E_ss_pct=np.nan)
    return dict(mufti_E_sl_pct=100 * float(np.mean(sl)), mufti_E_ss_pct=100 * float(np.mean(ss)))


def table(cp_t, cp_p, cf_t, cf_p, has_shock, xy):
    _, cp_hat = field_error(cp_t, cp_p)
    _, cf_hat = field_error(cf_t, cf_p)
    return dict(mufti_E_hat_cp_pct=cp_hat, mufti_E_hat_cf_pct=cf_hat, **shock_errors(cp_t, cp_p, has_shock, xy))
