"""runs/<case>_<grid>/ with case.cfg and mesh.su2 for every case and grid in ../cases.csv (same SU2 settings as production)."""
import csv
import os
from pathlib import Path

VV = Path(__file__).resolve().parents[1]
template = (VV.parent / 'template.cfg').read_text()
n = 0
for c in csv.DictReader(open(VV / 'cases.csv')):
    for g in c['grids'].split():
        d = VV / 'runs' / f"{c['case']}_{g}"
        d.mkdir(parents=True, exist_ok=True)
        (d / 'case.cfg').write_text(template.format(mach=c['Mach'], aoa=c['AOA'], re=c['Re'], mesh='mesh.su2'))
        m = d / 'mesh.su2'
        if not m.exists():
            m.symlink_to(os.path.relpath(VV / 'meshes' / f'rae2822_{g}.su2', d))
        n += 1
print(n, 'runs written under', VV / 'runs')
