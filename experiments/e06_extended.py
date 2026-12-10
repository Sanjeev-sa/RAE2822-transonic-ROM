"""E6: one model for Mach 0.6-1.2 on the pooled data (base500 + sup297 + tra300), fixed 20 % test split.
Three training sets: all cases / without the 18 flagged tra300 cases / also without the 102 sup297 cases
that missed the residual target. The test set is always the same; it is scored overall, per Mach regime,
per source set, and on its converged cases only."""
import numpy as np
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap
from rae_rom.backmap_mufti import MuftiBackmap

train, test = data.train_test_pool()
M = test.X[:, 0]
tests = {"all": test,
         "M<0.8": test.subset(M < 0.8), "0.8<=M<1": test.subset((M >= 0.8) & (M < 1)), "M>=1": test.subset(M >= 1),
         "converged only": test.subset(test.status == "clean")}
for src in np.unique(test.source):
    tests[f"source {src}"] = test.subset(test.source == src)

TRAINS = {
    "all": train,
    "no_flagged": train.subset(train.status != "flagged"),
    "no_flagged_no_unconverged": train.subset(~np.isin(train.status, ("flagged", "unconverged"))),
}
for tag, tr in TRAINS.items():
    print(f"\n== {tag}: train {len(tr)}  test {len(test)}", flush=True)
    summary, _, _ = pipeline.run(f"e06_extended_{tag}", tr, tests, data.surface_xy(),
                                 routes=("isomap", "pod", "ae"),
                                 backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap))
    show(summary[~summary.method.str.startswith("ceiling")])
