"""E13: learning curve on the Re-varied pool (base500 + tra300, Mach 0.6-1.2): 50 ... 640 training cases,
fixed test of 160 (the original 100 base test cases + 60 tra300), two nested random draws per size.
Scored overall and per Mach band, so the uneven Mach coverage stays visible."""
import numpy as np
import pandas as pd
from _common import show  # noqa: F401

from rae_rom import config, data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap
from rae_rom.backmap_mufti import MuftiBackmap

SIZES = (50, 100, 200, 300, 400, 500, 640)
EPOCHS = 1500
train, test = data.re_varied_pool()
xy = data.surface_xy()
M = test.X[:, 0]
tests = {"all": test, "M<0.8": test.subset(M < 0.8), "0.8<=M<1": test.subset((M >= 0.8) & (M < 1)),
         "M>=1": test.subset(M >= 1)}

out = config.RESULTS / "e13_revaried_learning_curve"
out.mkdir(parents=True, exist_ok=True)
rows = []
for seed in (0, 1):
    order = np.random.default_rng(seed).permutation(len(train))
    for n in SIZES:
        sub = train.subset(order[:n], f"n{n}")
        model = pipeline.Surrogates(epochs=EPOCHS, seed=seed, routes=("isomap", "pod", "ae"),
                                    backmaps=(KNNBackmap, ConvexBackmap, MuftiBackmap)).fit(sub)
        for tag, t in tests.items():
            s, _ = pipeline.score(model.predict(t), t, xy, tag)
            s["n_train"], s["seed"] = n, seed
            rows.append(s)
        pd.concat(rows).to_csv(out / "learning_curve.csv", index=False)   # saved after every size
        print(f"n={n} seed={seed} done", flush=True)

df = pd.concat(rows)
df = df[~df.method.str.startswith("ceiling")]
print(df[df.test == "all"].groupby(["method", "n_train"]).cp_median.mean().unstack().round(2).to_string())
