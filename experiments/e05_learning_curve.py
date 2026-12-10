"""E5: error against training-set size (test set fixed = 100 held-out cases), 2 nested random subsets per size."""
import numpy as np
import pandas as pd
from _common import show  # noqa: F401

from rae_rom import config, data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap
from rae_rom.backmap_mufti import MuftiBackmap

SIZES = (50, 100, 200, 300, 400)
EPOCHS = 1500
train, test, xy = data.base_train(), data.base_test(), data.surface_xy()
rows = []
for seed in (0, 1):
    order = np.random.default_rng(seed).permutation(len(train))
    for n in SIZES:
        sub = train.subset(order[:n], f"n{n}")
        model = pipeline.Surrogates(epochs=EPOCHS, seed=seed, backmaps=(KNNBackmap, ConvexBackmap, MuftiBackmap)).fit(sub)
        s, _ = pipeline.score(model.predict(test), test, xy, f"n{n}")
        s["n_train"], s["seed"] = n, seed
        rows.append(s)
        print(s[["method", "cp_median"]].assign(n=n, seed=seed).round(2).to_string(index=False), flush=True)

out = config.RESULTS / "e05_learning_curve"
out.mkdir(parents=True, exist_ok=True)
df = pd.concat(rows)
df.to_csv(out / "learning_curve.csv", index=False)
print(df.groupby(["method", "n_train"]).cp_median.mean().unstack().round(2).to_string())
