"""E14: main results on the Re-varied pool (train 640 / test 160, Mach 0.6-1.2, Re 3-8e6).
global          : one model for the whole range
global_reg      : same, shock-registered
global_pg       : same, Prandtl-Glauert inputs and beta*Cp target
plus_fixed_re   : training set + the 238 sup297 training cases (Re fixed) - does cheap fixed-Re data help?
subsonic / supersonic : separate models for M < 1 and M >= 1 (and each one asked about the other regime)
All are scored on the same 160 test cases, overall and per Mach band."""
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap
from rae_rom.backmap_mufti import MuftiBackmap

train, test = data.re_varied_pool()
sup_train, _ = data.train_test_pool(("sup297",))
xy = data.surface_xy()
M = test.X[:, 0]
bands = {"all": test, "M<0.8": test.subset(M < 0.8), "0.8<=M<1": test.subset((M >= 0.8) & (M < 1)),
         "M>=1": test.subset(M >= 1), "converged only": test.subset(test.status == "clean")}
kw = dict(routes=("isomap", "pod", "ae"), backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap))
Mt = train.X[:, 0]
RUNS = {
    "global": (train, bands, {}),
    "global_reg": (train, bands, {"registered": True}),
    "global_pg": (train, bands, {"inputs": "pg", "pg_target": True}),
    "plus_fixed_re": (data.concat([train, sup_train], "re_varied+fixed_re"), bands, {}),
    "subsonic": (train.subset(Mt < 1), {"M<1": test.subset(M < 1), "M>=1 (extrapolation)": test.subset(M >= 1)}, {}),
    "supersonic": (train.subset(Mt >= 1), {"M>=1": test.subset(M >= 1), "M<1 (extrapolation)": test.subset(M < 1)}, {}),
}
for name, (tr, tests, extra) in RUNS.items():
    print(f"\n== {name}: train {len(tr)}", flush=True)
    summary, _, _ = pipeline.run(f"e14_{name}", tr, tests, xy, **kw, **extra)
    show(summary[~summary.method.str.startswith("ceiling")])
