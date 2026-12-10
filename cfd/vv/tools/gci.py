"""Grid-convergence index (Celik et al. 2008, J. Fluids Eng. 130, 078001) and far-field check.

reads  runs/<case>_<grid>/history.csv and surface_flow.vtu
writes results/gci.csv        CL, CD, CMz, upper-shock position on L1-L3, observed order p,
                              extrapolated value, GCI of the medium (production) grid
       results/farfield.csv   production grid with the far field at 50 c and 100 c
       results/cp_grids_<case>.png, results/grid_convergence.png
"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

VV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VV.parent / 'tools'))
from vtu import read_vtu  # noqa: E402
from collect import read_history  # noqa: E402

OUT = VV / 'results'
GRIDS = ('L1', 'L2', 'L3')                 # coarse, medium (production), fine
COLOURS = {'L1': '#eb6834', 'L2': '#2a78d6', 'L3': '#222222'}


def n_cells(grid):
    for line in open(VV / 'meshes' / f'rae2822_{grid}.su2'):
        if line.startswith('NELEM='):
            return int(line.split('=')[1])


def surface(run):
    """upper and lower surface, each ordered from leading to trailing edge, as (x, Cp) arrays."""
    v = read_vtu(str(run / 'surface_flow.vtu'))
    xy, cp = v['Points'][:, :2].astype(float), v['Pressure_Coefficient'].astype(float)
    nb = {}
    for a, b in v['connectivity'].reshape(-1, 2):
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    te, le = int(xy[:, 0].argmax()), int(xy[:, 0].argmin())
    sides = []
    for start in nb[te]:
        path, prev, cur = [te], te, start
        while cur != le:
            path.append(cur)
            prev, cur = cur, [n for n in nb[cur] if n != prev][0]
        path.append(le)
        p = np.array(path[::-1])
        sides.append((xy[p, 0], cp[p], xy[p, 1].mean()))
    sides.sort(key=lambda s: -s[2])
    return [(x, c) for x, c, _ in sides]


def shock_x(x, cp):
    """upper-surface shock: steepest pressure rise between 10 % and 95 % chord (nan if none)."""
    m = (x > 0.1) & (x < 0.95)
    g = np.gradient(cp[m], x[m])
    i = int(np.argmax(g))
    return x[m][i] if g[i] > 5 else np.nan


def quantities(run):
    head, vals = read_history(run / 'history.csv')
    h = dict(zip(head, vals[-1]))
    (xu, cu), _ = surface(run)
    return {'CL': h['CL'], 'CD': h['CD'], 'CMz': h['CMz'], 'x_shock': shock_x(xu, cu)}


def celik(phi, h):
    """phi, h ordered fine -> coarse (grids 1, 2, 3). Returns p, extrapolated value, GCI_21 and GCI_32 (%)."""
    f1, f2, f3 = phi
    r21, r32 = h[1] / h[0], h[2] / h[1]
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0 or np.isnan([f1, f2, f3]).any():
        return dict(p=np.nan, ext=np.nan, gci21=np.nan, gci32=np.nan, monotonic=False)
    s = np.sign(e32 / e21)
    p = 2.0
    for _ in range(100):
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        p = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
    ext = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    gci21 = 125 * abs(e21 / f1) / (r21 ** p - 1)
    gci32 = 125 * abs(e32 / f2) / (r32 ** p - 1)
    return dict(p=p, ext=ext, gci21=gci21, gci32=gci32, monotonic=bool(s > 0))


def main():
    OUT.mkdir(exist_ok=True)
    h = {g: n_cells(g) ** -0.5 for g in GRIDS}
    cases = [c['case'] for c in csv.DictReader(open(VV / 'cases.csv'))]
    rows, far = [], []
    fig, axes = plt.subplots(2, len(cases), figsize=(2.6 * len(cases), 4.6))
    for j, case in enumerate(cases):
        runs = {g: VV / 'runs' / f'{case}_{g}' for g in GRIDS}
        if not all((r / 'history.csv').exists() for r in runs.values()):
            print('incomplete:', case)
            continue
        q = {g: quantities(r) for g, r in runs.items()}
        for k in ('CL', 'CD', 'CMz', 'x_shock'):
            phi = [q['L3'][k], q['L2'][k], q['L1'][k]]
            res = celik(phi, [h['L3'], h['L2'], h['L1']])
            rows.append(dict(case=case, quantity=k, L1=phi[2], L2=phi[1], L3=phi[0], p=res['p'],
                             extrapolated=res['ext'], GCI_production_pct=res['gci32'],
                             GCI_fine_pct=res['gci21'], monotonic=res['monotonic']))
        for i, k in enumerate(('CL', 'CD')):
            ax = axes[i, j]
            hs = [h[g] for g in GRIDS]
            ax.plot(hs, [q[g][k] for g in GRIDS], 'o-', color='#2a78d6')
            ext = rows[-4 + i]['extrapolated']
            if np.isfinite(ext):
                ax.plot(0, ext, 'k*', ms=8)
            ax.set_xlim(left=-0.0003)
            ax.set_title(f'{case}: {k}', fontsize=8)
            ax.set_xlabel(r'$h = N^{-1/2}$', fontsize=8)
        cfig, cax = plt.subplots(figsize=(4.2, 3.0))
        for g, r in runs.items():
            for k, (x, c) in enumerate(surface(r)):
                cax.plot(x, c, color=COLOURS[g], lw=1.1, label=f'{g} ({n_cells(g):,} cells)' if k == 0 else None)
        cax.invert_yaxis()
        cax.set(xlabel='x/c', ylabel='Cp', title=case)
        cax.legend(fontsize=7)
        cfig.tight_layout()
        cfig.savefig(OUT / f'cp_grids_{case}.png', dpi=200)
        plt.close(cfig)
        rfar = VV / 'runs' / f'{case}_L2_R100'
        if (rfar / 'history.csv').exists():
            a, b = q['L2'], quantities(rfar)
            far.append(dict(case=case, CL_R50=a['CL'], CL_R100=b['CL'], CD_R50=a['CD'], CD_R100=b['CD'],
                            CL_change_pct=100 * (b['CL'] - a['CL']) / a['CL'],
                            CD_change_counts=1e4 * (b['CD'] - a['CD'])))
    fig.tight_layout()
    fig.savefig(OUT / 'grid_convergence.png', dpi=200)
    for data, name in ((rows, 'gci.csv'), (far, 'farfield.csv')):
        if data:
            with open(OUT / name, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=data[0].keys())
                w.writeheader()
                w.writerows(data)
            print(open(OUT / name).read())


if __name__ == '__main__':
    main()
