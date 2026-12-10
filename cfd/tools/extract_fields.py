"""Near-field Mach and Cp of every converged case -> ../data/v2/fields.npz (input of the field ROM, E22).

Every case was run on the same mesh, so node k is the same point in every flow.vtu: the field snapshots
need no interpolation. Only the nodes inside BOX are kept (about 40,000 of the 44,341).

writes  ids (N,), xy (n, 2) node coordinates, tri (m, 3) triangles for contour plots (quads split in two),
        mach (N, n), cp (N, n) as float32
run     python3 tools/extract_fields.py          (inside cfd/, after collect.py)
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from rae_rom.vtu import read_vtu  # noqa: E402

MESH = ROOT / "mesh" / "rae2822_fine.su2"
OUT = ROOT.parent / "data" / "v2" / "fields.npz"
BOX = (-0.5, 2.0, -1.0, 1.0)             # x_min, x_max, y_min, y_max in chords


def read_mesh(path=MESH):
    lines = open(path).read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("NELEM"))
    cells = [list(map(int, l.split()[1:-1])) for l in lines[i + 1:i + 1 + int(lines[i].split("=")[1])]]
    j = next(k for k, l in enumerate(lines) if l.startswith("NPOIN"))
    n = int(lines[j].split("=")[1].split()[0])
    pts = np.array([list(map(float, l.split()[:2])) for l in lines[j + 1:j + 1 + n]])
    return pts, cells


def near_field(pts, cells):
    """node indices inside BOX and the triangles made only of those nodes (local numbering)"""
    x0, x1, y0, y1 = BOX
    keep = np.where((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1))[0]
    local = -np.ones(len(pts), int)
    local[keep] = np.arange(len(keep))
    tri = []
    for c in cells:
        l = local[c]
        if (l < 0).any():
            continue
        tri.append(l[:3])
        if len(l) == 4:
            tri.append(l[[0, 2, 3]])
    return keep, np.array(tri, np.int32)


def order_map(vtu_pts, mesh_pts):
    """index of each mesh node in the vtu point list (identity when SU2 kept the mesh order)"""
    if len(vtu_pts) == len(mesh_pts) and np.allclose(vtu_pts, mesh_pts, atol=1e-7):
        return np.arange(len(mesh_pts))
    from scipy.spatial import cKDTree
    d, idx = cKDTree(vtu_pts).query(mesh_pts)
    if d.max() > 1e-6:
        raise ValueError(f"flow.vtu points do not match the mesh (max distance {d.max():.2e})")
    return idx


def main():
    pts, cells = read_mesh()
    keep, tri = near_field(pts, cells)
    cases = list(csv.DictReader(open(ROOT.parent / "data" / "v2" / "cases.csv")))
    ids, mach, cp, perm, missing = [], [], [], None, []
    for k, c in enumerate(cases):
        f = ROOT / "runs" / f"case_{int(c['id']):04d}" / "flow.vtu"
        if not f.exists():
            missing.append(c["id"])
            continue
        v = read_vtu(str(f))
        if perm is None:
            perm = order_map(v["Points"][:, :2].astype(float), pts)
            print("node order:", "same as the mesh" if (perm == np.arange(len(pts))).all() else "remapped")
        sel = perm[keep]
        ids.append(int(c["id"]))
        mach.append(v["Mach"][sel].astype(np.float32))
        cp.append(v["Pressure_Coefficient"][sel].astype(np.float32))
        if k % 100 == 0:
            print(f"{k}/{len(cases)}", flush=True)
    np.savez(OUT, ids=np.array(ids), xy=pts[keep].astype(np.float32), tri=tri, mach=np.array(mach), cp=np.array(cp))
    print(f"{len(ids)} cases, {len(keep)} nodes, {len(tri)} triangles -> {OUT}")
    if missing:
        print("no flow.vtu for", len(missing), "cases:", ", ".join(missing[:20]))


if __name__ == "__main__":
    main()
