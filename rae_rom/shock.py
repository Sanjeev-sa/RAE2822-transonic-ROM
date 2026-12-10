"""Upper-surface shock detection.

detect()        : our detector. Gradient test of Mufti Eq. 11/13, searched only where the flow upstream is
                  locally supersonic (Cp < Cp*) and 0.05 < x/c < 0.95, and a shock counts only if the Cp jump
                  exceeds SHOCK_MIN_JUMP. A predicted field can therefore *miss* a shock.
detect_literal(): Eq. 11/13 exactly as written (no guards). It always returns a location.
Both are for subsonic freestream only (M < 1).
"""
import numpy as np

from . import config


def upper_surface(xy):
    """Indices of upper-surface nodes ordered from leading to trailing edge, and their x/c."""
    from .data import surface_sides
    up = surface_sides()[0]
    return up, xy[up, 0]


def cp_star(M):
    return 2 / (1.4 * M * M) * (((1 + 0.2 * M * M) / 1.2) ** 3.5 - 1)


def _start_end(g, ok, gamma=config.SHOCK_GAMMA):
    gmax = g[ok].max() if ok.any() else 0.0
    if gmax <= 0:
        return None
    r = np.where(ok, g / gmax, -1.0)
    above = np.where(r > gamma)[0]
    if not len(above):
        return None
    i = above[0]
    below = np.where(r[i + 1:] < gamma)[0]
    return i, (i + 1 + below[0]) if len(below) else len(g) - 1


def indices(cp_row, M, up, x):
    """-> (i_start, i_end) along `up` of a shock that passes the jump test, or None."""
    if M >= 1.0:
        return None
    c = cp_row[up]
    g = np.gradient(c, x)
    se = _start_end(g, (x > 0.05) & (x < 0.95) & (c < cp_star(M)))
    if se is None or abs(c[se[0]] - c[se[1]]) <= config.SHOCK_MIN_JUMP:
        return None
    return se


def detect(cp_row, M, up, x):
    """-> (has_shock, x_start, jump)"""
    if M >= 1.0:
        return False, np.nan, 0.0
    c = cp_row[up]
    g = np.gradient(c, x)
    se = _start_end(g, (x > 0.05) & (x < 0.95) & (c < cp_star(M)))
    if se is None:
        return False, np.nan, 0.0
    i, e = se
    jump = abs(c[i] - c[e])
    return bool(jump > config.SHOCK_MIN_JUMP), float(x[i]), float(jump)


def detect_literal(cp_row, up, x):
    """-> (x_start, jump) with Mufti Eq. 11 and 13 applied to the whole upper surface."""
    c = cp_row[up]
    g = np.gradient(c, x)
    i, e = _start_end(g, np.ones_like(g, bool))
    return float(x[i]), float(abs(c[i] - c[e]))
