"""E2 (H1): same as E1 but the surrogates see only Mach and AoA."""
from _common import show

from rae_rom import data, pipeline

summary, _, _ = pipeline.run("e02_no_reynolds", data.base_train(), {"test100": data.base_test()},
                             data.surface_xy(), cols=(0, 1))
show(summary)
