"""Shock registration of the upper surface.

Averaging neighbour snapshots whose shocks sit at different x/c smears the shock (the main weakness of any
snapshot-combination back-map, Mufti's included). Here every snapshot is first warped along x/c so that its
shock lands at one reference position x_ref; the ROM is built on the registered fields; the shock position is
predicted separately from the inputs; the predicted field is then warped back.

Warp (piecewise linear, leading edge kept fixed):   x knots (0, 0.05, x_s, 1)  <->  xi knots (0, 0.05, x_ref, 1)
Cases without a shock use x_s = x_ref (no warp).
"""
import numpy as np

from .shock import detect, upper_surface

LE = 0.05


class ShockRegistration:
    def __init__(self, xy):
        self.up, self.x = upper_surface(xy)

    def shock_positions(self, cp, mach):
        xs = np.array([detect(c, m, self.up, self.x)[1] if detect(c, m, self.up, self.x)[0] else np.nan
                       for c, m in zip(cp, mach)])
        return xs

    def fit(self, cp, mach):
        xs = self.shock_positions(cp, mach)
        self.x_ref = float(np.nanmedian(xs))
        return self.effective(xs)

    def effective(self, xs):
        return np.where(np.isnan(xs), self.x_ref, np.clip(xs, LE + 0.01, 0.98))

    def _move(self, F, xs, forward):
        out = F.copy()
        x = self.x
        for i, s in enumerate(xs):
            src, dst = np.array([0, LE, s, 1.0]), np.array([0, LE, self.x_ref, 1.0])
            if forward:      # value at registered coordinate xi comes from physical x(xi)
                where = np.interp(x, dst, src)
            else:            # value at physical x comes from registered xi(x)
                where = np.interp(x, src, dst)
            out[i, self.up] = np.interp(where, x, F[i, self.up])
        return out

    def warp(self, F, xs):
        return self._move(F, xs, True)

    def unwarp(self, F, xs):
        return self._move(F, xs, False)
