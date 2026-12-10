"""E9: separate models for subsonic (M < 1) and supersonic (M >= 1) freestream, against the global model of E6.
Same fixed test split as E6. Also the cross-regime test: the subsonic model asked for M >= 1."""
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap
from rae_rom.backmap_mufti import MuftiBackmap

train, test = data.train_test_pool()
sub_tr, sup_tr = train.subset(train.X[:, 0] < 1), train.subset(train.X[:, 0] >= 1)
sub_te, sup_te = test.subset(test.X[:, 0] < 1), test.subset(test.X[:, 0] >= 1)
kw = dict(routes=("isomap", "pod", "ae"), backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap))
xy = data.surface_xy()

for name, tr, tests in (("e09_subsonic_model", sub_tr, {"M<1": sub_te, "M>=1 (extrapolation)": sup_te}),
                        ("e09_supersonic_model", sup_tr, {"M>=1": sup_te, "M<1 (extrapolation)": sub_te})):
    print(f"\n== {name}: train {len(tr)}", flush=True)
    summary, _, _ = pipeline.run(name, tr, tests, xy, **kw)
    show(summary[~summary.method.str.startswith("ceiling")])
