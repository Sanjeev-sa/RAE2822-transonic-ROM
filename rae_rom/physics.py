"""Known physics used as constraints and as checks (gamma = 1.4, perfect gas).

cp_stag      : Cp at the stagnation point - isentropic for M < 1, behind a normal shock (Rayleigh pitot) for M > 1
cp_vacuum    : lowest possible Cp, -2/(gamma M^2)
PhysicsCorrection : applied after any reconstruction - a local correction at the nose that puts the stagnation
                    peak at cp_stag(M) (times the peak/cp_stag ratio of the training data, since the nodes
                    straddle the stagnation point); then Cp >= cp_vacuum and Cf >= 0
rh_check     : Rankine-Hugoniot consistency of a surface shock: pre-shock Cp -> local Mach -> normal-shock
               pressure jump -> expected post-shock Cp, compared with the field's own post-shock Cp
"""
import numpy as np

from .shock import indices, upper_surface

G = 1.4


def cp_stag(M):
    M = np.asarray(M, float)
    sub = 2 / (G * M ** 2) * ((1 + 0.2 * M ** 2) ** 3.5 - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sup = 2 / (G * M ** 2) * ((1.2 * M ** 2) ** 3.5 * (2.4 / (2.8 * M ** 2 - 0.4)) ** 2.5 - 1)
    return np.where(M < 1, sub, sup)


def cp_vacuum(M):
    return -2 / (G * np.asarray(M, float) ** 2)


class PhysicsCorrection:
    """Local constraint layer: a smooth bump (Gaussian in distance from the predicted stagnation node, width
    `width` chords) sets the stagnation peak to ratio * cp_stag(M); then Cp >= cp_vacuum and Cf >= 0.
    The bump only touches the nose region, so the rest of the predicted field is left as it is."""

    def __init__(self, width=0.01):
        self.width = width

    def fit(self, cp_train, mach_train, xy=None):
        from .data import surface_xy
        self.xy = surface_xy() if xy is None else xy
        # the surface nodes straddle the true stagnation point, so the sampled peak sits slightly below cp_stag
        self.ratio = float(np.median(cp_train.max(1) / cp_stag(mach_train)))
        return self

    def __call__(self, cp, cf, mach):
        cp = cp.copy()
        target = self.ratio * cp_stag(mach)
        for k in range(len(cp)):
            i = int(np.argmax(cp[k]))
            r = np.linalg.norm(self.xy - self.xy[i], axis=1)
            cp[k] += (target[k] - cp[k, i]) * np.exp(-0.5 * (r / self.width) ** 2)
        cp = np.maximum(cp, cp_vacuum(mach)[:, None])
        return cp, np.maximum(cf, 0.0)


def local_mach(cp, M):
    """isentropic local Mach from Cp at freestream Mach M"""
    p_pinf = 1 + 0.5 * G * M ** 2 * cp
    p0_pinf = (1 + 0.2 * M ** 2) ** 3.5
    return np.sqrt(np.maximum(5 * ((p0_pinf / np.maximum(p_pinf, 1e-9)) ** (1 / 3.5) - 1), 0))


def rh_check(cp, mach, xy):
    """-> per case |Cp_post - Cp_RH| at a detected shock (nan when there is no shock or no supersonic pre-shock flow)"""
    up, x = upper_surface(xy)
    out = np.full(len(cp), np.nan)
    for k in range(len(cp)):
        se = indices(cp[k], mach[k], up, x)
        if se is None:
            continue
        c = cp[k, up]
        M1 = local_mach(c[se[0]], mach[k])
        if M1 <= 1:
            continue
        p1 = 1 + 0.5 * G * mach[k] ** 2 * c[se[0]]
        p2 = p1 * (1 + 2 * G / (G + 1) * (M1 ** 2 - 1))
        out[k] = abs(c[se[1]] - (p2 - 1) / (0.5 * G * mach[k] ** 2))
    return out


def consistency(cp, cf, mach, xy):
    """summary of how well a set of fields obeys the constraints above"""
    stag = np.abs(cp.max(1) - cp_stag(mach))
    rh = rh_check(cp, mach, xy)
    return dict(stag_err_median=float(np.median(stag)),
                vacuum_violations=int((cp < cp_vacuum(mach)[:, None] - 1e-9).sum()),
                cf_negative=int((cf < 0).sum()),
                rh_err_median=float(np.nanmedian(rh)) if np.isfinite(rh).any() else np.nan,
                rh_cases=int(np.isfinite(rh).sum()))
