"""E15: PC-ROM, the physics-constrained reduced-order model (no neural network in the reconstruction).

  1. similarity scaling  : the ROM is built on beta*Cp, beta = sqrt|1 - M^2| (Prandtl-Glauert / Ackeret)
  2. shock registration  : upper-surface shocks aligned before reduction, moved back to the predicted position
  3. physical constraints: stagnation Cp from isentropic / pitot relations, Cp >= vacuum limit, Cf >= 0

Built on POD (+Kriging, +MLP) and on ISOMAP (+convex / KNN / Mufti back-maps). To separate the effects, the
constraint layer alone is also applied to the plain models. Data: E1 split (400/100) and the Re-varied pool (640/160)."""
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap
from rae_rom.backmap_mufti import MuftiBackmap
from rae_rom.physics import PhysicsCorrection

xy = data.surface_xy()
kw = dict(routes=("isomap", "pod"), backmaps=(KNNBackmap, ConvexBackmap, MuftiBackmap))
SPLITS = {"e1": (data.base_train(), data.base_test()), "pool": data.re_varied_pool()}

for split, (train, test) in SPLITS.items():
    pc = PhysicsCorrection().fit(train.cp, train.X[:, 0])
    plain = pipeline.Surrogates(**kw).fit(train)
    full = pipeline.RegisteredSurrogates(xy, inputs="pg", pg_target=True, **kw).fit(train)
    preds = {}
    for name, p in plain.predict(test).items():
        if name.startswith("ceiling"):
            continue
        preds[name] = p
        preds["constraints | " + name] = pc(*p, test.X[:, 0])
    for name, p in full.predict(test).items():
        if name.startswith("REG ceiling"):
            continue
        preds["PC-ROM | " + name.replace("REG ", "")] = pc(*p, test.X[:, 0])
    tag = "test100" if split == "e1" else "all"
    summary, _ = pipeline.evaluate(f"e15_pc_rom_{split}", {tag: (preds, test)}, xy,
                                   info=dict(train=len(train), test=len(test), stag_ratio=pc.ratio))
    print(f"\n== {split}: train {len(train)} test {len(test)}")
    show(summary)
