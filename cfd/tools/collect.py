"""Gather every finished case: named per-case CSVs, one master table, and the ROM data set.

per case  runs/case_<id>/case_<id>_M<..>_AoA<..>_Re<..>_history.csv   every iteration, all residuals and coefficients
          runs/case_<id>/case_<id>_M<..>_AoA<..>_Re<..>_surface.csv   451 surface nodes: Cp, p, Mach, T, Cf, y+
all cases ../data/v2/all_cases_summary.csv   one row per case: inputs, final value of every history column,
                                             iterations, CL drift, y+, status
          ../data/v2/cp_surface_all.csv, cf_surface_all.csv  x/c and one column per case (same layout as v1)
ROM       ../data/v2/cases.csv, surface.npz, history.npz

status: clean   - SU2 finished, CL/CD settled before the 10000-iteration cap, rms[Rho] < -6,
                  CL changed < 0.5 % over the last 200 iterations
        flagged - anything else (left out of the "clean" ROM runs)
"""
import csv
from pathlib import Path

import numpy as np

from vtu import read_vtu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / 'data' / 'v2'
ITER_CAP = 10000
RHO_MAX = -6.0
DRIFT_MAX = 0.5
SURFACE_FIELDS = {'Pressure_Coefficient': 'Cp', 'Pressure': 'p', 'Mach': 'Mach', 'Temperature': 'T',
                  'Y_Plus': 'y_plus', 'Heat_Flux': 'heat_flux'}


def read_history(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip().strip('"') for h in rows[0]]
    vals = np.array([[float(v) for v in r] for r in rows[1:] if r])
    return head, vals


def node_map(xy, ref):
    idx = np.array([int(np.argmin(np.hypot(*(xy - p).T))) for p in ref])
    gap = np.hypot(*(xy[idx] - ref).T).max()
    assert gap < 1e-5, f'surface nodes do not match the reference ({gap:.2e})'
    return idx


def case_name(c):
    return (f"case_{int(c['id']):04d}_M{float(c['Mach']):.4f}_AoA{float(c['AOA']):.3f}"
            f"_Re{float(c['Re']):.3e}".replace('e+06', 'e6'))


def write_csv(path, header, table):
    np.savetxt(path, table, delimiter=',', fmt='%.10g', comments='', header=','.join(header))


def surface_table(v, idx, ref):
    cf = v['Skin_Friction_Coefficient'][idx, :2].astype(float)
    cols = {'x': ref[:, 0], 'y': ref[:, 1]}
    cols.update({short: v[name][idx] for name, short in SURFACE_FIELDS.items() if name in v})
    cols.update({'Cf_x': cf[:, 0], 'Cf_y': cf[:, 1], 'Cf_mag': np.linalg.norm(cf, axis=1)})
    return cols


def status_of(head, vals):
    h = dict(zip(head, vals.T))
    it = h['Inner_Iter']
    tail = h['CL'][it >= it[-1] - 200]
    drift = 100 * (tail[-1] - tail[0]) / max(abs(tail[-1]), 1e-3)
    iters = int(it[-1]) + 1
    ok = iters < ITER_CAP and h['rms[Rho]'][-1] < RHO_MAX and abs(drift) < DRIFT_MAX
    return iters, drift, 'clean' if ok else 'flagged'


def main():
    ref = np.loadtxt(ROOT / 'mesh' / 'surface_xy_dataset_order.txt')
    with open(ROOT / 'cases.csv') as f:
        cases = list(csv.DictReader(f))
    summary, rom, surf, hist, idx = [], [], {k: [] for k in ('cp', 'cf', 'cf_vec', 'yplus')}, {}, None
    for c in cases:
        d = ROOT / 'runs' / f"case_{int(c['id']):04d}"
        log = d / 'su2.log'
        if not (log.exists() and 'Exit Success' in log.read_text(errors='ignore')):
            print('not finished:', d.name)
            continue
        name = case_name(c)
        head, vals = read_history(d / 'history.csv')
        write_csv(d / f'{name}_history.csv', head, vals)
        v = read_vtu(str(d / 'surface_flow.vtu'))
        if idx is None:
            idx = node_map(v['Points'][:, :2].astype(float), ref)
        s = surface_table(v, idx, ref)
        write_csv(d / f'{name}_surface.csv', list(s), np.column_stack(list(s.values())))

        iters, drift, status = status_of(head, vals)
        wt = d / 'wall_time.txt'
        wall = int(wt.read_text()) if wt.exists() else None
        final = {k: vals[-1, i] for i, k in enumerate(head) if k not in ('Time_Iter', 'Outer_Iter', 'Inner_Iter')}
        base = dict(id=int(c['id']), set=c['set'], Mach=c['Mach'], AOA=c['AOA'], Re=c['Re'], status=status,
                    iters=iters, cl_drift_pct=round(drift, 4), yplus_max=float(s['y_plus'].max()),
                    yplus_median=float(np.median(s['y_plus'])), wall_time_s=wall)
        summary.append({**base, **final, 'name': name})
        rom.append({**base, 'rms_rho': final['rms[Rho]'], 'CL': final['CL'], 'CD': final['CD'], 'CMz': final['CMz']})
        surf['cp'].append(s['Cp']); surf['cf'].append(s['Cf_mag']); surf['yplus'].append(s['y_plus'])
        surf['cf_vec'].append(np.column_stack([s['Cf_x'], s['Cf_y']]))
        h = dict(zip(head, vals.T))
        hist[f"{int(c['id']):04d}"] = np.column_stack([h['Inner_Iter'], h['CL'], h['CD'], h['rms[Rho]']]).astype(np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    for rows, fname in ((summary, 'all_cases_summary.csv'), (rom, 'cases.csv')):
        with open(OUT / fname, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    names = [r['name'] for r in summary]
    for key, fname in (('cp', 'cp_surface_all.csv'), ('cf', 'cf_surface_all.csv')):
        write_csv(OUT / fname, ['x/c', 'y/c'] + names, np.column_stack([ref, np.array(surf[key]).T]))
    np.savez_compressed(OUT / 'surface.npz', ids=[r['id'] for r in rom], xy=ref,
                        **{k: np.array(v, float) for k, v in surf.items()})
    np.savez_compressed(OUT / 'history.npz', **hist)
    n_clean = sum(r['status'] == 'clean' for r in rom)
    print(f'{len(rom)} cases collected, {n_clean} clean, {len(rom) - n_clean} flagged -> {OUT}')


if __name__ == '__main__':
    main()
