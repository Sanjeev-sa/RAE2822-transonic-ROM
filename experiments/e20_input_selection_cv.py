"""E20: choose the inputs of the Cp and Cf models from the training data only (5-fold CV on the 640 training cases).
For each fold the latent space (POD, autoencoder) is built once; the MLP is then trained with (Mach, AoA) and with
(Mach, AoA, Re). The Cp and Cf errors on the held-out fold decide, per output, whether Re is used.
The 160 test cases are not touched."""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from _common import show  # noqa: F401  (sets the import path)

from rae_rom import config, data
from rae_rom.autoencoder import autoencoder
from rae_rom.embed import PODEmbedding, Stacker
from rae_rom.metrics import rel_l2
from rae_rom.regress import mlp

seed = int(os.environ.get("RAE_SEED", 0))
INPUTS = {"Mach, AoA": [0, 1], "Mach, AoA, Re": [0, 1, 2]}
out = config.RESULTS / "e20_input_selection"
out.mkdir(parents=True, exist_ok=True)

train, _ = data.re_varied_pool()
rows = []
for fold, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(train.X)):
    fit, val = train.subset(np.isin(np.arange(len(train)), a)), train.subset(np.isin(np.arange(len(train)), b))
    stack = Stacker().fit(fit.cp, fit.cf)
    Y = stack.join(fit.cp, fit.cf)
    routes = {"POD+MLP": PODEmbedding().fit(Y), "AE+MLP": autoencoder(seed=seed).fit(Y)}
    for route, lat in routes.items():
        z = lat.z
        decode = lat.inverse if route == "POD+MLP" else lat.decode
        for tag, cols in INPUTS.items():
            net = mlp(seed=seed).fit(fit.X[:, cols], z)
            cp, cf = stack.split(decode(net.predict(val.X[:, cols])))
            e_cp, e_cf = rel_l2(val.cp, cp), rel_l2(val.cf, cf)
            M = val.X[:, 0]
            for band, m in {"all": M > 0, "M<0.8": M < 0.8, "0.8<=M<1": (M >= 0.8) & (M < 1), "M>=1": M >= 1}.items():
                rows.append(dict(fold=fold, route=route, inputs=tag, band=band, n=int(m.sum()),
                                 cp_median=np.median(e_cp[m]), cf_median=np.median(e_cf[m])))
        print(f"fold {fold} {route} done", flush=True)

cv = pd.DataFrame(rows)
cv.to_csv(out / "cv_folds.csv", index=False)
mean = cv.groupby(["route", "band", "inputs"])[["cp_median", "cf_median"]].mean().round(2).unstack("inputs")
mean.to_csv(out / "cv_mean.csv")
print(mean.to_string())

choice = []
for (route, band), g in cv.groupby(["route", "band"]):
    m = g.groupby("inputs")[["cp_median", "cf_median"]].mean()
    choice.append(dict(route=route, band=band, cp_uses=m.cp_median.idxmin(), cf_uses=m.cf_median.idxmin()))
choice = pd.DataFrame(choice)
choice.to_csv(out / "choice.csv", index=False)
print(choice.to_string(index=False))
