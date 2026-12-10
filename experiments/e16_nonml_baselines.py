"""E16: non-ML reduced-order models from the literature, on the same splits:
local POD + Kriging per flow regime (Dupuis et al.) and ISOMAP-Local LLE with NPBM inverse mapping (Li & Song 2024),
each also with the physics constraint layer."""
from _common import show

from rae_rom import data, pipeline
from rae_rom.baselines import IsomapLocalLLE, LocalPODRegime
from rae_rom.physics import PhysicsCorrection

xy = data.surface_xy()
SPLITS = {"e1": (data.base_train(), data.base_test()), "pool": data.re_varied_pool()}
for split, (train, test) in SPLITS.items():
    pc = PhysicsCorrection().fit(train.cp, train.X[:, 0])
    preds = {}
    for B in (LocalPODRegime, IsomapLocalLLE):
        p = B().fit(train, xy)(test.X)
        preds[B.name] = p
        preds["constraints | " + B.name] = pc(*p, test.X[:, 0])
    tag = "test100" if split == "e1" else "all"
    summary, _ = pipeline.evaluate(f"e16_nonml_{split}", {tag: (preds, test)}, xy)
    print(f"\n== {split}: train {len(train)} test {len(test)}")
    show(summary)
