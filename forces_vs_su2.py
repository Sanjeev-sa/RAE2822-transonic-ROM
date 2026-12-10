"""Production load integration (rae_rom.forces) against the loads reported by SU2.

The SU2 surface data of each run are mapped onto the database surface nodes and passed
through forces.coefficients twice: with |Cf| (the paper's convention) and with the signed
tangential shear. Both are compared with the SU2 history.

usage (from the repository root):  python forces_vs_su2.py [run folders]
"""
import os
import sys

import numpy as np

from rae_rom import forces
from rae_rom.data import surface_sides, surface_xy
from rae_rom.vtu import read_vtu
from cf_sign_check import RUNS, cfg_value, su2_loads


def to_database_nodes(v):
    """index of the SU2 surface point at each database node, and the largest mismatch"""
    xy_db = np.asarray(surface_xy())[:, :2]
    xy_su2 = np.asarray(v["Points"])[:, :2]
    d = np.linalg.norm(xy_db[:, None, :] - xy_su2[None, :, :], axis=2)
    idx = d.argmin(1)
    return idx, d[np.arange(len(idx)), idx].max()


def signed_shear(xy, cfv):
    """tangential shear along the downstream tangent of each side, as forces.py uses it"""
    out = np.linalg.norm(cfv, axis=1)
    rev_len, tot_len, rev_nodes = 0.0, 0.0, set()
    for side in surface_sides():
        p = xy[side]
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        out[side] = np.sum(cfv[side] * t, axis=1)
        ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
        neg = 0.5 * (out[side][1:] + out[side][:-1]) < 0
        rev_len += ds[neg].sum()
        tot_len += ds.sum()
        rev_nodes |= set(np.asarray(side)[out[side] < 0].tolist())
    return out, 100 * rev_len / tot_len, 100 * len(rev_nodes) / len(xy)


def main():
    runs = sys.argv[1:] or RUNS
    print(f"{'run':<12}{'map err':>9}{'rev len%':>9}{'rev nod%':>9}"
          f"{'CL SU2':>10}{'CL |Cf|':>10}{'CL sign':>10}{'CD SU2':>10}{'CD |Cf|':>10}{'CD sign':>10}"
          f"{'|Cf|-SU2':>10}{'sign-SU2':>10}{'|Cf|-sign':>10}")
    for run in runs:
        v = read_vtu(os.path.join(run, "surface_flow.vtu"))
        idx, err = to_database_nodes(v)
        xy = np.asarray(surface_xy())[:, :2]
        cp = np.asarray(v["Pressure_Coefficient"])[idx]
        cfv = np.asarray(v["Skin_Friction_Coefficient"])[idx, :2]
        cf_signed, rev_len, rev_nodes = signed_shear(xy, cfv)
        cf_mag = np.linalg.norm(cfv, axis=1)
        alpha = cfg_value(run, "AOA")
        clm, cdm, _ = (c[0] for c in forces.coefficients(cp[None], cf_mag[None], np.array([alpha])))
        cls, cds, _ = (c[0] for c in forces.coefficients(cp[None], cf_signed[None], np.array([alpha])))
        cl0, cd0 = su2_loads(run)
        cts = lambda a, b: 1e4 * (a - b)
        print(f"{os.path.basename(run):<12}{err:>9.1e}{rev_len:>9.1f}{rev_nodes:>9.1f}"
              f"{cl0:>10.5f}{clm:>10.5f}{cls:>10.5f}{cd0:>10.6f}{cdm:>10.6f}{cds:>10.6f}"
              f"{cts(cdm, cd0):>10.2f}{cts(cds, cd0):>10.2f}{cts(cdm, cds):>10.2f}")
    print("last three columns: drag differences in counts; lift in the CL columns to 1e-5")


if __name__ == "__main__":
    main()
