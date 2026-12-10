"""Write one SU2 config per (case, mesh) into runs/<mesh>/<case>/."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MESHES = {'old': 'rae2822_old.su2', 'fine': 'rae2822_fine.su2'}
template = (ROOT / 'template.cfg').read_text()

with open(ROOT / 'cases.csv') as f:
    cases = list(csv.DictReader(f))
for tag, mesh in MESHES.items():
    for c in cases:
        d = ROOT / 'runs' / tag / c['case']
        d.mkdir(parents=True, exist_ok=True)
        cfg = template.format(mach=c['mach'], aoa=c['aoa'], re=c['re'], mesh=str(ROOT / 'meshes' / mesh))
        (d / 'case.cfg').write_text(cfg)
        print(d)
