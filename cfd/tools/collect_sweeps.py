"""Gather the finished sweep cases -> ../data/v2/sweeps.npz (same surface order as the ROM data set).

writes  ids, set, X (Mach, AoA, Re), cp, cf (451 nodes), CL, CD, CMz (SU2 history), status
run     python3 tools/collect_sweeps.py     (inside cfd/, after the sweep job)
"""
import csv
from pathlib import Path

import numpy as np

from collect import node_map, read_history, status_of
from vtu import read_vtu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "data" / "v2" / "sweeps.npz"


def main():
    ref = np.loadtxt(ROOT / "mesh" / "surface_xy_dataset_order.txt")
    rows = list(csv.DictReader(open(ROOT / "sweeps.csv")))
    keep, idx = {k: [] for k in ("ids", "set", "X", "cp", "cf", "CL", "CD", "CMz", "status")}, None
    for c in rows:
        d = ROOT / "runs" / f"case_{int(c['id']):04d}"
        log = d / "su2.log"
        if not (log.exists() and "Exit Success" in log.read_text(errors="ignore")):
            print("not finished:", d.name)
            continue
        v = read_vtu(str(d / "surface_flow.vtu"))
        if idx is None:
            idx = node_map(v["Points"][:, :2].astype(float), ref)
        head, vals = read_history(d / "history.csv")
        h = dict(zip(head, vals[-1]))
        keep["ids"].append(int(c["id"]))
        keep["set"].append(c["set"])
        keep["X"].append([float(c["Mach"]), float(c["AOA"]), float(c["Re"])])
        keep["cp"].append(v["Pressure_Coefficient"][idx].astype(float))
        keep["cf"].append(np.linalg.norm(v["Skin_Friction_Coefficient"][idx, :2].astype(float), axis=1))
        keep["CL"].append(h["CL"]); keep["CD"].append(h["CD"]); keep["CMz"].append(h["CMz"])
        keep["status"].append(status_of(head, vals)[2])
    np.savez(OUT, **{k: np.array(v) for k, v in keep.items()})
    st = np.array(keep["status"])
    print(f"{len(st)} sweep cases, {(st == 'clean').sum()} clean -> {OUT}")


if __name__ == "__main__":
    main()
