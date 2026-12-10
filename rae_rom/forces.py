"""Lift, drag and pitching moment from surface Cp and |Cf|.

Pressure acts along the inward normal; friction acts along the surface tangent pointing downstream
(|Cf| has no sign, so reversed-flow regions are counted as forward friction - a small error in drag).
Moments are taken about x/c = 0.25, nose-up positive. Unit chord, freestream at angle of attack alpha.
"""
import numpy as np

from .data import surface_sides, surface_xy


def _panels():
    xy = surface_xy()
    up, lo = surface_sides()
    loop = np.r_[up, lo[::-1][1:-1]]            # LE -> TE over the top, back to LE underneath
    return xy, loop, up, lo


def coefficients(cp, cf, alpha_deg):
    """cp, cf: (n, 451); alpha in degrees -> CL, CD, CM, each (n,)"""
    xy, _, up, lo = _panels()
    fx = np.zeros(len(cp))
    fy = np.zeros(len(cp))
    mz = np.zeros(len(cp))
    for side, sign in ((up, 1.0), (lo, -1.0)):
        p = xy[side]
        d = np.diff(p, axis=0)                   # panel vectors, LE -> TE
        ds = np.linalg.norm(d, axis=1)
        t = d / ds[:, None]                      # downstream tangent
        n = sign * np.c_[-t[:, 1], t[:, 0]]      # outward normal
        mid = 0.5 * (p[1:] + p[:-1])
        cpm = 0.5 * (cp[:, side][:, 1:] + cp[:, side][:, :-1])
        cfm = 0.5 * (cf[:, side][:, 1:] + cf[:, side][:, :-1])
        dfx = (-cpm * n[:, 0] + cfm * t[:, 0]) * ds
        dfy = (-cpm * n[:, 1] + cfm * t[:, 1]) * ds
        fx += dfx.sum(1)
        fy += dfy.sum(1)
        mz += (-(mid[:, 0] - 0.25) * dfy + mid[:, 1] * dfx).sum(1)
    a = np.radians(alpha_deg)
    CL = fy * np.cos(a) - fx * np.sin(a)
    CD = fy * np.sin(a) + fx * np.cos(a)
    return CL, CD, mz
