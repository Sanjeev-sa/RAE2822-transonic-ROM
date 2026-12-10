"""E17: (a) direct force models - Kriging and MLP from (Mach, AoA, Re) straight to CL, CD, CM - as the reference
for the forces integrated from predicted fields; (b) physics consistency (stagnation Cp, vacuum limit, Cf >= 0,
Rankine-Hugoniot jump at the shock) of the CFD data itself and of every saved prediction on the two main splits."""
import numpy as np
import pandas as pd
from _common import show  # noqa: F401

from rae_rom import config, data, forces, physics
from rae_rom.regress import kriging, mlp

xy = data.surface_xy()
SPLITS = {"test100": (data.base_train(), data.base_test()), "all": data.re_varied_pool()}
out = config.RESULTS / "e17_forces_physics"
out.mkdir(parents=True, exist_ok=True)

rows = []
for tag, (train, test) in SPLITS.items():
    F_tr = np.column_stack(forces.coefficients(train.cp, train.cf, train.X[:, 1]))
    F_te = np.column_stack(forces.coefficients(test.cp, test.cf, test.X[:, 1]))
    Xtr, Xte = train.X.copy(), test.X.copy()
    Xtr[:, 2], Xte[:, 2] = np.log10(Xtr[:, 2]), np.log10(Xte[:, 2])
    for name, model in (("direct Kriging", kriging(3)), ("direct MLP", mlp())):
        P = model.fit(Xtr, F_tr).predict(Xte)
        d = np.abs(P - F_te)
        rows.append(dict(split=tag, method=name, CL_abs_median=np.median(d[:, 0]),
                         CD_counts_median=1e4 * np.median(d[:, 1]), CM_abs_median=np.median(d[:, 2])))
direct = pd.DataFrame(rows)
direct.to_csv(out / "direct_forces.csv", index=False)
print(direct.round(4).to_string(index=False))

rows = []
for tag, (_, test) in SPLITS.items():
    M = test.X[:, 0]
    rows.append(dict(split=tag, source="CFD", method="CFD data", **physics.consistency(test.cp, test.cf, M, xy)))
    for f in sorted(config.RESULTS.glob(f"*/pred_{tag}.npz")):
        z = np.load(f)
        if len(z["ids"]) != len(test) or not (z["ids"] == test.ids).all():
            continue
        for key in z.files:
            if key == "ids" or "ceiling" in key:
                continue
            cp, cf = z[key][:, :451], z[key][:, 451:]
            rows.append(dict(split=tag, source=f.parent.name, method=key, **physics.consistency(cp, cf, M, xy)))
cons = pd.DataFrame(rows)
cons.to_csv(out / "physics_consistency.csv", index=False)
print(cons.round(4).to_string(index=False))
