"""E4: choose ISOMAP dimension and neighbour count on the training set only (5-fold CV).
Each fold: ISOMAP on the training part, Kriging input -> latent, convex back-map, error on the held-out part.
Kriging is used instead of the MLP here only to keep the sweep cheap."""
import numpy as np
import pandas as pd
from _common import show  # noqa: F401
from sklearn.model_selection import KFold

from rae_rom import config, data, metrics
from rae_rom.backmap import ConvexBackmap
from rae_rom.embed import IsomapEmbedding, Stacker
from rae_rom.regress import kriging

train = data.base_train()
rows = []
for dim in (3, 5, 8, 10, 15, 20):
    for nb in (6, 10, 15, 20):
        errs = []
        for a, b in KFold(5, shuffle=True, random_state=config.SEED).split(train.X):
            st = Stacker().fit(train.cp[a], train.cf[a])
            Y = st.join(train.cp[a], train.cf[a])
            iso = IsomapEmbedding(dim, nb).fit(Y)
            gp = kriging(3).fit(train.X[a], iso.z)
            bm = ConvexBackmap(k=10).fit(iso.z, Y)
            cp, _ = st.split(bm(gp.predict(train.X[b])))
            errs.append(np.median(metrics.rel_l2(train.cp[b], cp)))
        rows.append(dict(dim=dim, neighbours=nb, cv_cp_median=float(np.mean(errs))))
        print(rows[-1], flush=True)

out = config.RESULTS / "e04_tuning"
out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows).sort_values("cv_cp_median")
df.to_csv(out / "isomap_sweep.csv", index=False)
print(df.head(8).to_string(index=False))
