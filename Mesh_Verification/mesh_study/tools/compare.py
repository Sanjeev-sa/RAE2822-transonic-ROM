"""Compare old dataset (old mesh, 1000 iterations) with converged runs on the old and fine meshes.
Writes comparison/summary.csv and comparison/case_<id>.png."""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'comparison'
OUT.mkdir(exist_ok=True)
ref = np.load(ROOT / 'meshes' / 'dataset_reference.npz')
xy_ref = ref['xy']


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip().strip('"') for h in rows[0]]
    vals = np.array([[float(v) for v in r] for r in rows[1:] if r])
    return {h: vals[:, i] for i, h in enumerate(head)}


def surface(run):
    s = read_csv(run / 'surface_flow.csv')
    xy = np.column_stack([s['x'], s['y']])
    order = [int(np.argmin(np.hypot(*(xy - p).T))) for p in xy_ref]   # map onto the dataset node order
    cf = np.hypot(s['Skin_Friction_Coefficient_x'], s['Skin_Friction_Coefficient_y'])
    return s['Pressure_Coefficient'][order], cf[order], s['Y_Plus'][order]


def history(run):
    h = read_csv(run / 'history.csv')
    return {k: h[k][-1] for k in ('CL', 'CD', 'CMz', 'rms[Rho]')} | {'iters': int(h['Inner_Iter'][-1]) + 1}


def rel(a, b):
    return 100 * np.linalg.norm(a - b) / np.linalg.norm(b)


rows = []
with open(ROOT / 'cases.csv') as f:
    cases = list(csv.DictReader(f))
upper = xy_ref[:, 1] >= 0
for c in cases:
    cid = c['case']
    old_run, fine_run = ROOT / 'runs' / 'old' / cid, ROOT / 'runs' / 'fine' / cid
    cp_o, cf_o, yp_o = surface(old_run)
    cp_f, cf_f, yp_f = surface(fine_run)
    has_ref = f'cp_{cid}' in ref.files            # case9 is an experiment case, not in the dataset
    cp_d, cf_d = (ref[f'cp_{cid}'], ref[f'cf_{cid}']) if has_ref else (None, None)
    ho, hf = history(old_run), history(fine_run)
    rows.append(dict(case=cid, mach=c['mach'], aoa=c['aoa'], re=c['re'],
                     CL_old=ho['CL'], CL_fine=hf['CL'], CD_old=ho['CD'], CD_fine=hf['CD'],
                     iters_old=ho['iters'], iters_fine=hf['iters'], rho_old=ho['rms[Rho]'], rho_fine=hf['rms[Rho]'],
                     yplus_max_old=yp_o.max(), yplus_max_fine=yp_f.max(),
                     cp_diff_dataset_vs_oldconv=rel(cp_d, cp_o) if has_ref else np.nan, cp_diff_old_vs_fine=rel(cp_o, cp_f),
                     cf_diff_old_vs_fine=rel(cf_o, cf_f)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    order = np.argsort(xy_ref[:, 0])
    for side, ls in ((upper, '-'), (~upper, '--')):
        idx = order[side[order]]
        x = xy_ref[idx, 0]
        if has_ref:
            ax[0].plot(x, cp_d[idx], 'k', ls=ls, lw=1, label='dataset (old mesh, 1000 it)' if ls == '-' else None)
            ax[1].plot(x, cf_d[idx], 'k', ls=ls, lw=1)
        ax[0].plot(x, cp_o[idx], 'C1', ls=ls, lw=1, label='old mesh, converged' if ls == '-' else None)
        ax[0].plot(x, cp_f[idx], 'C0', ls=ls, lw=1.4, label='fine mesh (y+<1), converged' if ls == '-' else None)
        ax[1].plot(x, cf_o[idx], 'C1', ls=ls, lw=1)
        ax[1].plot(x, cf_f[idx], 'C0', ls=ls, lw=1.4)
    for fn, key in ((f'exp_{cid}_cp.dat', 0), (f'exp_{cid}_cf.dat', 1)):   # optional experimental points (x/c, value)
        fe = ROOT / 'experiment' / fn
        if fe.exists():
            e = np.loadtxt(fe, comments='#')
            ax[key].plot(e[:, 0], e[:, 1], 'ks', ms=3, mfc='none', label='experiment (Cook et al. 1979)')
    ax[0].invert_yaxis(); ax[0].set_ylabel('Cp'); ax[1].set_ylabel('|Cf|')
    for a in ax: a.set_xlabel('x/c'); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle(f"case {cid}: M={c['mach']}, AoA={c['aoa']}, Re={float(c['re']):.3g}  (solid upper, dashed lower)")
    fig.tight_layout(); fig.savefig(OUT / f'case_{cid}.png', dpi=200); plt.close(fig)

with open(OUT / 'summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
