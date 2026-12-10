"""E12: is fixed-Re data enough above Mach 0.8? Train on base500 + sup297 (Re fixed at 6.756e6 above M 0.8),
test on the tra300 cases (Re 3-8e6) far from 6.756e6 and near it."""
import numpy as np
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap

base, sup, tra = data.all_sets()
train = data.concat([base, sup], "base+sup")
t = tra.subset(tra.X[:, 0] >= 0.8)
far = np.abs(t.X[:, 2] - 6.756e6) > 1.5e6
summary, _, _ = pipeline.run("e12_reynolds_transfer", train,
                             {"tra300 M>=0.8, Re far from 6.76e6": t.subset(far),
                              "tra300 M>=0.8, Re near 6.76e6": t.subset(~far)},
                             data.surface_xy(), routes=("isomap", "pod", "ae"),
                             backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap))
show(summary[~summary.method.str.startswith("ceiling")])
