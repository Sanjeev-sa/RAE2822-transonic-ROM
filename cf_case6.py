"""Case 6 upper-surface skin friction: SU2 against AR-138 (if given).

usage: python cf_case6.py cfd/vv/runs/case9_L2/surface_flow.vtu [ar138_case6_cf.csv]
"""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rae_rom.vtu import read_vtu


def upper_mask(xy, dx=0.004):
    # the lower surface rises above y = 0 near the trailing edge, so split
    # each point against the local mid-line of the two surfaces instead
    x, y = xy[:, 0], xy[:, 1]
    up = np.zeros(len(x), dtype=bool)
    for i in range(len(x)):
        near = np.abs(x - x[i]) < dx
        mid = 0.5 * (y[near].max() + y[near].min())
        up[i] = y[i] >= mid
    return up


G, MINF, R = 1.4, 0.729, 0.89   # gamma, freestream Mach, turbulent recovery factor


def to_wall_basis(cf, cp):
    # SU2: tau_w / (0.5 rho_inf U_inf^2); AR-138: tau_w / (0.5 rho_w U_e^2).
    # Edge state from isentropic flow at the local wall pressure, wall
    # temperature from the adiabatic-wall recovery relation.
    k = 0.5 * (G - 1)
    p = 1 + 0.5 * G * MINF**2 * cp                       # p / p_inf
    t0 = 1 + k * MINF**2                                 # T0 / T_inf
    me2 = ((t0 * p ** (-(G - 1) / G)) - 1) / k           # edge Mach^2
    te = t0 / (1 + k * me2)                              # T_e / T_inf
    tw = te * (1 + R * k * me2)                          # T_w / T_inf
    ue2 = me2 * te / MINF**2                             # (U_e / U_inf)^2
    return cf / ((p / tw) * ue2)


def upper_cf(path):
    v = read_vtu(path)
    xy = np.asarray(v["Points"])[:, :2]
    cf = np.linalg.norm(v["Skin_Friction_Coefficient"], axis=1)
    cf = to_wall_basis(cf, np.asarray(v["Pressure_Coefficient"]))
    up = upper_mask(xy)
    i = np.argsort(xy[up, 0])
    return xy[up, 0][i], cf[up][i]


def main():
    x, cf = upper_cf(sys.argv[1])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(x, 1e3 * cf, "-", lw=1.2, label="present, SU2 RANS-SA (wall-based)")
    if len(sys.argv) > 2:
        e = np.loadtxt(sys.argv[2], delimiter=",", skiprows=1)
        ax.plot(e[:, 0], 1e3 * e[:, 1], "ko", mfc="none", ms=4,
                label="experiment, Cook et al. (1979), probes B")
    ax.set(xlabel="x/c", ylabel=r"upper-surface $C_f\times10^3$", xlim=(0, 1), ylim=(0, 6))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("fig08b_cf_case6.png", dpi=300)
    fig.savefig("fig08b_cf_case6.pdf")
    print("saved fig08b_cf_case6.png / .pdf")


if __name__ == "__main__":
    main()
