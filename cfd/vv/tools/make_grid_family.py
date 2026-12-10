"""Systematically refined RAE2822 grids for the grid-convergence study (Celik et al. 2008).

Every length scale is divided by the same factor s (surface spacing, first cell, growth ratio exponent,
outer cell sizes, far-field points), so the three grids are geometrically similar:
    L1 coarse  s = 1/1.5      L2 medium  s = 1  (the production mesh)      L3 fine  s = 1.5
Usage: python make_grid_family.py ../../mesh/rae2822_surface_451.dat meshes/
Optional far-field check: R_FAR=100 python make_grid_family.py <surface> <out> --level 2
"""
import os
import sys

import gmsh
import numpy as np
from scipy.interpolate import CubicSpline

H_WALL, BL_RATIO, BL_THICK = 2e-6, 1.12, 0.025
SIZE_MIN, SIZE_MAX, N_FAR = 0.004, 3.5, 90
R_FAR = float(os.environ.get('R_FAR', 50.0))
LEVELS = {1: 1 / 1.5, 2: 1.0, 3: 1.5}


def resample(xy, s):
    """Same point clustering as the original surface, s times as many points (TE stays a sharp corner)."""
    if s == 1:
        return xy
    loop = np.vstack([xy, xy[:1]])
    i = np.arange(len(loop))
    sx, sy = CubicSpline(i, loop[:, 0]), CubicSpline(i, loop[:, 1])
    n = int(round(len(xy) * s))
    t = np.linspace(0, len(xy), n + 1)[:-1]
    out = np.column_stack([sx(t), sy(t)])
    le = int(np.argmin(np.abs(t - np.argmin(xy[:, 0]))))     # keep the exact leading-edge point
    out[le] = xy[np.argmin(xy[:, 0])]
    return out


def build(xy, s, out):
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.model.add('rae2822')
    geo = gmsh.model.geo
    pts = [geo.addPoint(x, y, 0) for x, y in xy]
    wall = [geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    for ln in wall:
        geo.mesh.setTransfiniteCurve(ln, 2)
    c = geo.addPoint(0.5, 0, 0)
    fp = [geo.addPoint(0.5 + R_FAR * np.cos(a), R_FAR * np.sin(a), 0) for a in (0, np.pi / 2, np.pi, 1.5 * np.pi)]
    arcs = [geo.addCircleArc(fp[i], c, fp[(i + 1) % 4]) for i in range(4)]
    for a in arcs:
        geo.mesh.setTransfiniteCurve(a, int(round(N_FAR * s / 4)) + 1)
    fluid = geo.addPlaneSurface([geo.addCurveLoop(arcs), geo.addCurveLoop(wall)])
    geo.synchronize()
    gmsh.model.addPhysicalGroup(1, wall, name='AIRFOIL')
    gmsh.model.addPhysicalGroup(1, arcs, name='FARFIELD')
    gmsh.model.addPhysicalGroup(2, [fluid], name='FLUID')

    f = gmsh.model.mesh.field
    bl = f.add('BoundaryLayer')
    f.setNumbers(bl, 'CurvesList', wall)
    f.setNumber(bl, 'Size', H_WALL / s)
    f.setNumber(bl, 'Ratio', BL_RATIO ** (1 / s))
    f.setNumber(bl, 'Thickness', BL_THICK)
    f.setNumber(bl, 'Quads', 1)
    f.setNumbers(bl, 'FanPointsList', [pts[0]])
    f.setAsBoundaryLayer(bl)
    dist = f.add('Distance')
    f.setNumbers(dist, 'CurvesList', wall)
    f.setNumber(dist, 'Sampling', 20)
    thr = f.add('Threshold')
    f.setNumber(thr, 'InField', dist)
    f.setNumber(thr, 'SizeMin', SIZE_MIN / s)
    f.setNumber(thr, 'SizeMax', SIZE_MAX / s)
    f.setNumber(thr, 'DistMin', 0.03)
    f.setNumber(thr, 'DistMax', 40.0)
    f.setAsBackgroundMesh(thr)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
    gmsh.option.setNumber('Mesh.Algorithm', 6)
    gmsh.model.mesh.generate(2)
    gmsh.write(out)
    _, tags, _ = gmsh.model.mesh.getElements(2)
    cells = sum(len(t) for t in tags)
    gmsh.finalize()
    return cells


if __name__ == '__main__':
    surf, outdir = sys.argv[1], sys.argv[2]
    levels = [int(sys.argv[sys.argv.index('--level') + 1])] if '--level' in sys.argv else LEVELS
    xy = np.loadtxt(surf)
    os.makedirs(outdir, exist_ok=True)
    for L in levels:
        s = LEVELS[L]
        tag = f'L{L}' + ('' if R_FAR == 50 else f'_R{int(R_FAR)}')
        pts = resample(xy, s)
        cells = build(pts, s, os.path.join(outdir, f'rae2822_{tag}.su2'))
        print(f'{tag}: s = {s:.3f}, surface nodes {len(pts)}, cells {cells}, first cell {H_WALL / s:.2e} c')
