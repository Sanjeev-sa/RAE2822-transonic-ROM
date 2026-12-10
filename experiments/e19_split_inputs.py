"""E19: split inputs - Cp predicted from (Mach, AoA), Cf from (Mach, AoA, Re).
Same routes as E10 / E14; compare with e10_routes_plain, e14_global and e18_*_s<seed> at the same seed.
    RAE_SEED=0 python e19_split_inputs.py"""
import os

from _common import mach_bands, show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap
from rae_rom.backmap_mufti import MuftiBackmap

seed = int(os.environ.get("RAE_SEED", 0))
xy = data.surface_xy()
pool_train, pool_test = data.re_varied_pool()
kw = dict(routes=("isomap", "pod", "ae"), backmaps=(KNNBackmap, ConvexBackmap, MuftiBackmap), seed=seed, split=True)

RUNS = {
    "base": (data.base_train(), {"test100": data.base_test()}),
    "pool": (pool_train, mach_bands(pool_test)),
}
for name, (train, tests) in RUNS.items():
    print(f"\n== split inputs, {name}, seed {seed}", flush=True)
    summary, _, _ = pipeline.run(f"e19_split_{name}_s{seed}", train, tests, xy, **kw)
    show(summary[~summary.method.str.contains("ceiling")])
