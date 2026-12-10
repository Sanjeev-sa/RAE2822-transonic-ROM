"""RAE2822 hybrid mesh with a resolved boundary layer (first cell for y+ < 1).
Keeps the 451 surface nodes of the original mesh, so surface outputs stay node-for-node comparable.
    python make_fine_mesh.py rae2822_surface_451.dat 2e-6 rae2822_fine.su2"""
import sys
import gmsh
import numpy as np

surf_file, h_wall, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
R_FAR, N_FAR = 50.0, 90            # same farfield as the original mesh
BL_RATIO, BL_THICK = 1.12, 0.025   # geometric growth, total layer thickness (chords)

xy = np.loadtxt(surf_file)
gmsh.initialize()
gmsh.option.setNumber('General.Terminal', 0)
gmsh.model.add('rae2822')
geo = gmsh.model.geo

wall_pts = [geo.addPoint(x, y, 0) for x, y in xy]
wall_lines = [geo.addLine(wall_pts[i], wall_pts[(i + 1) % len(wall_pts)]) for i in range(len(wall_pts))]
for ln in wall_lines:
    geo.mesh.setTransfiniteCurve(ln, 2)

c = geo.addPoint(0.5, 0, 0)
far_pts = [geo.addPoint(0.5 + R_FAR * np.cos(t), R_FAR * np.sin(t), 0) for t in (0, np.pi / 2, np.pi, 3 * np.pi / 2)]
far_arcs = [geo.addCircleArc(far_pts[i], c, far_pts[(i + 1) % 4]) for i in range(4)]
for a in far_arcs:
    geo.mesh.setTransfiniteCurve(a, N_FAR // 4 + 1)

loop_far = geo.addCurveLoop(far_arcs)
loop_wall = geo.addCurveLoop(wall_lines)
fluid = geo.addPlaneSurface([loop_far, loop_wall])
geo.synchronize()

gmsh.model.addPhysicalGroup(1, wall_lines, name='AIRFOIL')
gmsh.model.addPhysicalGroup(1, far_arcs, name='FARFIELD')
gmsh.model.addPhysicalGroup(2, [fluid], name='FLUID')

f = gmsh.model.mesh.field
bl = f.add('BoundaryLayer')
f.setNumbers(bl, 'CurvesList', wall_lines)
f.setNumber(bl, 'Size', h_wall)
f.setNumber(bl, 'Ratio', BL_RATIO)
f.setNumber(bl, 'Thickness', BL_THICK)
f.setNumber(bl, 'Quads', 1)
f.setNumbers(bl, 'FanPointsList', [wall_pts[0]])      # sharp trailing edge
f.setAsBoundaryLayer(bl)

dist = f.add('Distance')
f.setNumbers(dist, 'CurvesList', wall_lines)
f.setNumber(dist, 'Sampling', 20)
thr = f.add('Threshold')
f.setNumber(thr, 'InField', dist)
f.setNumber(thr, 'SizeMin', 0.004)
f.setNumber(thr, 'SizeMax', 3.5)
f.setNumber(thr, 'DistMin', 0.03)
f.setNumber(thr, 'DistMax', 40.0)
f.setAsBackgroundMesh(thr)
gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
gmsh.option.setNumber('Mesh.Algorithm', 6)

gmsh.model.mesh.generate(2)
gmsh.write(out)
n = len(gmsh.model.mesh.getNodes()[0])
types, tags, _ = gmsh.model.mesh.getElements(2)
print(f'{out}: {n} nodes, {sum(len(t) for t in tags)} cells, first cell {h_wall:g} c')
gmsh.finalize()
