"""E8: does Prandtl-Glauert help? E1 split, three set-ups:
raw   : inputs (Mach, AoA, Re)
beta  : inputs (Mach, beta, AoA, log10 Re),  beta = sqrt|1 - M^2|
scaled: same inputs, and the ROM is built on beta*Cp (the Prandtl-Glauert similarity variable)"""
import pandas as pd
from _common import show

from rae_rom import config, data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap

xy, train, test = data.surface_xy(), data.base_train(), data.base_test()
SETUPS = {"raw": {}, "beta": {"inputs": "pg"}, "scaled": {"inputs": "pg", "pg_target": True}}
rows = []
for tag, kw in SETUPS.items():
    model = pipeline.Surrogates(backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap), **kw).fit(train)
    s, _ = pipeline.score(model.predict(test), test, xy, tag)
    rows.append(s)
    show(s)
out = config.RESULTS / "e08_prandtl_glauert"
out.mkdir(parents=True, exist_ok=True)
pd.concat(rows).to_csv(out / "summary.csv", index=False)
