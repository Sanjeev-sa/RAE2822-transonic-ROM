"""Effect of storing |Cf| instead of the signed wall shear on the integrated loads.

For each run: loads with |Cf| along the downstream tangent (the paper's convention),
loads with the signed tangential shear, and the loads reported by SU2.

usage (from the repository root):
    python cf_sign_check.py                    # the four verification cases on L2
    python cf_sign_check.py cfd/vv/runs/XXX    # any run folders
"""
import csv
import glob
import os
import sys

import numpy as np

from rae_rom.vtu import read_vtu
from cf_case6 import upper_mask

RUNS = ["cfd/vv/runs/case9_L2", "cfd/vv/runs/0154_L2", "cfd/vv/runs/1065_L2", "cfd/vv/runs/1045_L2"]


def cfg_value(run, key):
    for f in glob.glob(os.path.join(run, "*.cfg")):
        for line in open(f):
            if line.split("=")[0].strip() == key:
                return float(line.split("=")[1].split("%")[0])
    return np.nan


def su2_loads(run):
    files = glob.glob(os.path.join(run, "history*.csv"))
    if not files:
        return np.nan, np.nan
    rows = list(csv.reader(open(files[0])))
    head = [h.strip().strip('"') for h in rows[0]]
    last = rows[-1]
    get = lambda k: float(last[head.index(k)]) if k in head else np.nan
    return get("CL"), get("CD")


def sides(xy):
    up = upper_mask(xy)
    iu = np.where(up)[0][np.argsort(xy[up, 0])]
    il = np.where(~up)[0][np.argsort(xy[~up, 0])]
    return iu, il


def loads(xy, cp, cfv, alpha):
    """returns (CL, CD) with |Cf| and with signed shear, and the reversed share of the surface"""
    out = {"mag": np.zeros(2), "signed": np.zeros(2)}
    rev, total = 0.0, 0.0
    for idx, sign in zip(sides(xy), (1.0, -1.0)):
        p = xy[idx]
        d = np.diff(p, axis=0)
        ds = np.linalg.norm(d, axis=1)
        t = d / ds[:, None]
        n = sign * np.c_[-t[:, 1], t[:, 0]]
        cpm = 0.5 * (cp[idx][1:] + cp[idx][:-1])
        vm = 0.5 * (cfv[idx][1:] + cfv[idx][:-1])
        tau_t = np.sum(vm * t, axis=1)                       # signed tangential shear
        mag = 0.5 * (np.linalg.norm(cfv[idx][1:], axis=1) + np.linalg.norm(cfv[idx][:-1], axis=1))
        for key, cf in (("mag", mag), ("signed", tau_t)):
            f = ((-cpm[:, None] * n + cf[:, None] * t) * ds[:, None]).sum(0)
            out[key] += f
        rev += ds[tau_t < 0].sum()
        total += ds.sum()
    a = np.radians(alpha)
    res = {}
    for key, (fx, fy) in out.items():
        res[key] = (fy * np.cos(a) - fx * np.sin(a), fy * np.sin(a) + fx * np.cos(a))
    return res, 100 * rev / total


def closed_loads(xy, cp, cfv, alpha):
    """closed contour (upper LE->TE, lower TE->LE, back to start), shear taken as the full vector"""
    iu, il = sides(xy)
    loop = np.r_[iu, il[::-1], iu[:1]]
    p = xy[loop]
    d = np.diff(p, axis=0)
    ds = np.linalg.norm(d, axis=1)
    t = d / ds[:, None]
    mid = 0.5 * (p[1:] + p[:-1])
    n = np.c_[t[:, 1], -t[:, 0]]
    if np.sum(((mid - mid.mean(0)) * n).sum(1)) < 0:
        n = -n                                               # outward
    cpm = 0.5 * (cp[loop][1:] + cp[loop][:-1])
    vm = 0.5 * (cfv[loop][1:] + cfv[loop][:-1])
    fx, fy = ((-cpm[:, None] * n + vm) * ds[:, None]).sum(0)
    a = np.radians(alpha)
    return fy * np.cos(a) - fx * np.sin(a), fy * np.sin(a) + fx * np.cos(a)


def main():
    runs = sys.argv[1:] or RUNS
    print(f"{'run':<16}{'M':>6}{'alpha':>7}{'rev. %':>8}{'CD |Cf|':>10}{'CD sign':>10}{'dCD cts':>9}"
          f"{'CL |Cf|':>9}{'CL sign':>9}{'dCL':>9}{'CD SU2':>9}{'CL SU2':>8}{'CD clsd':>9}{'CL clsd':>9}")
    for run in runs:
        v = read_vtu(os.path.join(run, "surface_flow.vtu"))
        xy = np.asarray(v["Points"])[:, :2]
        cp = np.asarray(v["Pressure_Coefficient"])
        cfv = np.asarray(v["Skin_Friction_Coefficient"])[:, :2]
        alpha, mach = cfg_value(run, "AOA"), cfg_value(run, "MACH_NUMBER")
        res, rev = loads(xy, cp, cfv, alpha)
        (clm, cdm), (cls, cds) = res["mag"], res["signed"]
        cl_su2, cd_su2 = su2_loads(run)
        clc, cdc = closed_loads(xy, cp, cfv, alpha)
        print(f"{os.path.basename(run):<16}{mach:>6.3f}{alpha:>7.2f}{rev:>8.1f}{cdm:>10.5f}{cds:>10.5f}"
              f"{1e4 * (cdm - cds):>9.2f}{clm:>9.4f}{cls:>9.4f}{clm - cls:>9.4f}{cd_su2:>9.5f}{cl_su2:>8.4f}"
              f"{cdc:>9.5f}{clc:>9.4f}")


if __name__ == "__main__":
    main()
