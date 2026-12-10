"""E18: are the rankings of E14 (global), E10 (plain) and E2 (no Re) more than seed noise?
Re-runs them with the network seed taken from RAE_SEED (seed 0 = the original runs).
    RAE_SEED=1 python e18_seed_check.py"""
import os

from _common import mach_bands, show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap
from rae_rom.backmap_mufti import MuftiBackmap

seed = int(os.environ.get("RAE_SEED", 1))
xy = data.surface_xy()
base_train, base_test = data.base_train(), {"test100": data.base_test()}
pool_train, pool_test = data.re_varied_pool()
backmaps = (KNNBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap)

RUNS = {
    "e02": (base_train, base_test, dict(cols=(0, 1))),
    "e10_plain": (base_train, base_test, dict(routes=("isomap", "pod", "ae", "direct"), backmaps=backmaps)),
    "e14_global": (pool_train, mach_bands(pool_test), dict(routes=("isomap", "pod", "ae"), backmaps=backmaps)),
}
for name, (train, tests, kw) in RUNS.items():
    print(f"\n== {name}, seed {seed}", flush=True)
    summary, _, _ = pipeline.run(f"e18_{name}_s{seed}", train, tests, xy, seed=seed, **kw)
    show(summary[~summary.method.str.startswith("ceiling")])
