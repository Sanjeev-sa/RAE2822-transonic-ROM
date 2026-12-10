"""E1: train on the 400 base cases, test on the 100 held-out cases (Mach 0.6-0.8)."""
from _common import show

from rae_rom import data, pipeline

summary, _, model = pipeline.run("e01_baseline", data.base_train(), {"test100": data.base_test()}, data.surface_xy())
show(summary)
print(model.info())
