"""E26: generalisation along one-parameter sweeps (Mach, Re, AoA) that are not in the training set.

The surface ROMs are trained on the usual 640 Re-varied cases (seed 0) and evaluated on the sweep cases
of cfd/tools/make_sweeps.py; loads (CL, CD, CM) come from the predicted Cp and Cf, shock position and
strength from the predicted upper-surface Cp. Writes results/e26_sweeps/: sweep_loads.csv (one row per
case and method, CFD included), pred_sweeps.npz, summary.csv. Needs data/v2/sweeps.npz (collect_sweeps.py).
"""
import numpy as np
import pandas as pd

from _common import show

from rae_rom import config, data, forces, pipeline, shock
from rae_rom.backmap import ConvexBackmap
from rae_rom.backmap_mufti import MuftiBackmap

NAME = "e26_sweeps"
KEEP = {"AE+MLP | decoder": "ae", "Direct MLP": "direct", "ISOMAP+MLP | Convex (Eq. 7 with w >= 0)": "convex",
        "ISOMAP+MLP | Mufti (affine, Eq. 6-8)": "affine", "POD+MLP": "pod", "POD+Kriging": "krig"}


def sweep_set():
    f = config.DATA / "v2" / "sweeps.npz"
    if not f.exists():
        import runpy
        import sys
        sys.path.insert(0, str(config.ROOT / "cfd" / "tools"))
        runpy.run_path(str(config.ROOT / "cfd" / "tools" / "collect_sweeps.py"), run_name="__main__")
    z = np.load(config.DATA / "v2" / "sweeps.npz")
    s = data.FlowSet("sweeps", z["X"], z["cp"], z["cf"], z["ids"], z["status"], z["set"].astype(object))
    return s, z


def loads_and_shocks(cp, cf, X):
    xy = data.surface_xy()
    up, x = shock.upper_surface(xy)
    CL, CD, CM = forces.coefficients(cp, cf, X[:, 1])
    sh = np.array([shock.detect(c, m, up, x) for c, m in zip(cp, X[:, 0])], dtype=float)
    return dict(CL=CL, CD=CD, CM=CM, has_shock=sh[:, 0].astype(bool), x_shock=sh[:, 1], jump=sh[:, 2])


def main():
    train, _ = data.re_varied_pool()
    sweeps, z = sweep_set()
    model = pipeline.Surrogates(routes=("isomap", "pod", "ae", "direct"), backmaps=(ConvexBackmap, MuftiBackmap),
                                seed=config.SEED).fit(train)
    preds = {KEEP[k]: v for k, v in model.predict(sweeps).items() if k in KEEP}
    xy = data.surface_xy()
    summary, _ = pipeline.score({k: v for k, v in preds.items()}, sweeps, xy, "sweeps")
    out = config.RESULTS / NAME
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, (cp, cf) in [("cfd", (sweeps.cp, sweeps.cf))] + list(preds.items()):
        q = loads_and_shocks(cp, cf, sweeps.X)
        rows.append(pd.DataFrame(dict(method=method, id=sweeps.ids, sweep=sweeps.source, Mach=sweeps.X[:, 0],
                                      AOA=sweeps.X[:, 1], Re=sweeps.X[:, 2], status=sweeps.status, **q)))
    loads = pd.concat(rows)
    loads["CL_su2"] = np.tile(z["CL"], len(rows)); loads["CD_su2"] = np.tile(z["CD"], len(rows))
    loads["CM_su2"] = np.tile(z["CMz"], len(rows))
    loads.to_csv(out / "sweep_loads.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    np.savez_compressed(out / "pred_sweeps.npz", ids=sweeps.ids, X=sweeps.X, sweep=sweeps.source.astype(str),
                        cfd_cp=sweeps.cp, cfd_cf=sweeps.cf, **{f"{k}_cp": v[0] for k, v in preds.items()},
                        **{f"{k}_cf": v[1] for k, v in preds.items()})
    show(summary)


if __name__ == "__main__":
    main()
