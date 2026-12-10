"""E3 (H2-H4): train on one side of an input range, test beyond it. Pool = all 500 base cases."""
import sys

from _common import show

from rae_rom import data, pipeline

pool = data.concat([data.base_train(), data.base_test()], "base500")
M, A, R = pool.X.T
SPLITS = {
    "mach": (M < 0.72, M >= 0.74),
    "reynolds": (R < 6e6, R > 7e6),
    "aoa": (A < 3.5, A > 4.2),
}

for name in sys.argv[1:] or SPLITS:
    tr, te = SPLITS[name]
    print(f"\n== {name}: train {tr.sum()}  test {te.sum()}")
    summary, _, _ = pipeline.run(f"e03_extrap_{name}", pool.subset(tr, "train"),
                                 {f"beyond_{name}": pool.subset(te, "test")}, data.surface_xy())
    show(summary)
