"""E10: the three latent routes side by side on the E1 split (400 -> 100):
ISOMAP + back-maps, autoencoder + learned decoder, POD; plus the direct MLP (inputs -> 902 values) as a reference.
Each in three versions: plain, shock-registered, Prandtl-Glauert scaled."""
from _common import show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap, KRRBackmap
from rae_rom.backmap_mufti import MuftiBackmap

xy, train, test = data.surface_xy(), data.base_train(), data.base_test()
kw = dict(routes=("isomap", "pod", "ae", "direct"), backmaps=(KNNBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap))
VERSIONS = {"plain": {}, "registered": {"registered": True}, "pg_scaled": {"inputs": "pg", "pg_target": True}}
for tag, extra in VERSIONS.items():
    print(f"\n== {tag}", flush=True)
    summary, _, _ = pipeline.run(f"e10_routes_{tag}", train, {"test100": test}, xy, **kw, **extra)
    show(summary)
