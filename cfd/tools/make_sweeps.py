"""Parameter sweeps for the generalisation figures: one input varied, the other two fixed.
None of these conditions is in the ROM training set.

  Mach sweep   ids 3001-3025   M 0.60-1.20, alpha 2.5 deg, Re 6.5e6
  Re sweep     ids 3101-3111   Re 3-8e6,    M 0.80, alpha 2.5 deg
  AoA sweep    ids 3201-3211   alpha 0-5,   M 0.78, Re 6.5e6

writes  ../sweeps.csv, runs/case_<id>/ (same template and mesh as the database), jobs/sweeps.txt
run     python3 tools/make_sweeps.py        (inside cfd/), then submit jobs/job_chunk.pbs with LIST=jobs/sweeps.txt
"""
import csv
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MESH = ROOT / "mesh" / "rae2822_fine.su2"
SWEEPS = {"mach": (3001, "Mach", np.linspace(0.60, 1.20, 25), dict(AOA=2.5, Re=6.5e6)),
          "re": (3101, "Re", np.linspace(3e6, 8e6, 11), dict(Mach=0.80, AOA=2.5)),
          "aoa": (3201, "AOA", np.linspace(0.0, 5.0, 11), dict(Mach=0.78, Re=6.5e6))}


def cases():
    out = []
    for name, (first, var, values, fixed) in SWEEPS.items():
        for k, v in enumerate(values):
            c = dict(fixed, **{var: float(v)})
            out.append(dict(id=first + k, set=f"sweep_{name}", Mach=round(c["Mach"], 6), AOA=round(c["AOA"], 6),
                            Re=round(c["Re"], 1)))
    return out


def main():
    rows = cases()
    with open(ROOT / "sweeps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    template = (ROOT / "template.cfg").read_text()
    todo = []
    for c in rows:
        d = ROOT / "runs" / f"case_{c['id']:04d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "case.cfg").write_text(template.format(mach=c["Mach"], aoa=c["AOA"], re=c["Re"], mesh="mesh.su2"))
        m = d / "mesh.su2"
        if not m.exists():
            shutil.copy(MESH, m) if os.environ.get("COPY_MESH") == "1" else m.symlink_to(os.path.relpath(MESH, d))
        todo.append(f"runs/case_{c['id']:04d}")
    (ROOT / "jobs" / "sweeps.txt").write_text("\n".join(todo) + "\n")
    print(len(rows), "sweep cases written; list in jobs/sweeps.txt")


if __name__ == "__main__":
    main()
