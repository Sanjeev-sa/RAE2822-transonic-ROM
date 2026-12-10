"""E21: the direct MLP (inputs -> all 902 surface values) on the Re-varied pool, with and without
output-specific inputs, next to the autoencoder route.
    RAE_SEED=0 python e21_direct_pool.py"""
import os

from _common import mach_bands, show

from rae_rom import data, pipeline

seed = int(os.environ.get("RAE_SEED", 0))
xy = data.surface_xy()
train, test = data.re_varied_pool()
kw = dict(routes=("ae", "direct"), seed=seed)
for name, extra in (("joint", {}), ("split", {"split": True})):
    print(f"\n== {name} inputs, pool, seed {seed}", flush=True)
    summary, _, _ = pipeline.run(f"e21_direct_{name}_s{seed}", train, mach_bands(test), xy, **kw, **extra)
    show(summary[~summary.method.str.contains("ceiling")])
