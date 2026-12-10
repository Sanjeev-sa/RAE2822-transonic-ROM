"""Shock-jump error on the shocks that both models find (transonic band).

Checks whether "decoder 12.3% vs convex 5.0%" holds on the same cases.

usage (from the repository root):
    python shock_common_check.py            # lists models, compares every pair with "ae"
    python shock_common_check.py ae convex  # one pair
"""
import sys

import numpy as np

from rae_rom.paper.fig_results import _test, preds, _shocks


def jump_err(j_rom, j_cfd):
    return 100 * np.abs(j_rom - j_cfd) / np.abs(j_cfd)


def main():
    test = _test()
    P = preds(test)
    M = test.X[:, 0]
    band = (M >= 0.8) & (M < 1.0)
    has, _, jump = _shocks(test.cp, M)
    ref = has & band
    print("models available:", sorted(P))
    print(f"CFD shocks in the transonic band: {ref.sum()}")

    found, jumps = {}, {}
    for m in P:
        h, _, j = _shocks(P[m][0], M)
        found[m], jumps[m] = ref & h, j

    pairs = [tuple(sys.argv[1:3])] if len(sys.argv) > 2 else [("ae", m) for m in P if m != "ae"]
    print(f"\n{'pair':<22}{'n own a':>8}{'n own b':>8}{'med a own':>11}{'med b own':>11}"
          f"{'n both':>8}{'med a both':>12}{'med b both':>12}{'b better':>10}")
    for a, b in pairs:
        both = found[a] & found[b]
        ea = jump_err(jumps[a], jump)
        eb = jump_err(jumps[b], jump)
        print(f"{a + ' vs ' + b:<22}{found[a].sum():>8}{found[b].sum():>8}"
              f"{np.median(ea[found[a]]):>11.1f}{np.median(eb[found[b]]):>11.1f}"
              f"{both.sum():>8}{np.median(ea[both]):>12.1f}{np.median(eb[both]):>12.1f}"
              f"{(eb[both] < ea[both]).sum():>6}/{both.sum()}")


if __name__ == "__main__":
    main()
