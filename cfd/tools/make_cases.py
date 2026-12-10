"""Write runs/case_<id>/ for every case in cases.csv (or only the ids given on the command line).

Each folder gets case.cfg and mesh.su2 (a link to mesh/rae2822_fine.su2; COPY_MESH=1 copies the file).
"""
import csv
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MESH = ROOT / 'mesh' / 'rae2822_fine.su2'


def case_dir(cid):
    return ROOT / 'runs' / f'case_{int(cid):04d}'


def main(only=None):
    template = (ROOT / 'template.cfg').read_text()
    copy = os.environ.get('COPY_MESH') == '1'
    with open(ROOT / 'cases.csv') as f:
        cases = list(csv.DictReader(f))
    n = 0
    for c in cases:
        if only and str(int(c['id'])) not in only:
            continue
        d = case_dir(c['id'])
        d.mkdir(parents=True, exist_ok=True)
        (d / 'case.cfg').write_text(template.format(mach=c['Mach'], aoa=c['AOA'], re=c['Re'], mesh='mesh.su2'))
        m = d / 'mesh.su2'
        if not m.exists():
            shutil.copy(MESH, m) if copy else m.symlink_to(os.path.relpath(MESH, d))
        n += 1
    print(n, 'case folders written under', ROOT / 'runs')


if __name__ == '__main__':
    main({str(int(a)) for a in sys.argv[1:]} or None)
