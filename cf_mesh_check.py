"""Case 6 upper-surface C_f on every mesh level, against AR-138.

usage (from the repository root):
    python cf_mesh_check.py                       # all cfd/vv/runs/case9_L*/
    python cf_mesh_check.py run_a/surface_flow.vtu run_b/surface_flow.vtu
"""
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cf_case6 import upper_cf

EXP = "ar138_case6_cf.csv"


def runs():
    paths = sys.argv[1:] or sorted(glob.glob("cfd/vv/runs/case9_L*/surface_flow.vtu"))
    if not paths:
        sys.exit("no surface_flow.vtu found; pass the paths explicitly")
    return paths


def main():
    exp = np.loadtxt(EXP, delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    print(f"{'mesh':<12}" + "".join(f"x/c={x:<6.3f}" for x in exp[:, 0]))
    for path in runs():
        name = os.path.basename(os.path.dirname(path)).split("_")[-1]
        x, cf = upper_cf(path)
        ax.plot(x, 1e3 * cf, lw=1.0, label=name)
        at = np.interp(exp[:, 0], x, cf)
        print(f"{name:<12}" + "".join(f"{1e3 * c:<10.3f}" for c in at))
    print(f"{'experiment':<12}" + "".join(f"{1e3 * c:<10.3f}" for c in exp[:, 1]))

    ax.plot(exp[:, 0], 1e3 * exp[:, 1], "ko", mfc="none", ms=4,
            label="experiment, Cook et al. (1979)")
    ax.set(xlabel="x/c", ylabel=r"upper-surface $C_f\times10^3$ (wall-based)",
           xlim=(0, 1), ylim=(0, 6))
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("figS_cf_mesh.png", dpi=300)
    fig.savefig("figS_cf_mesh.pdf")
    print("saved figS_cf_mesh.png / .pdf")


if __name__ == "__main__":
    main()
