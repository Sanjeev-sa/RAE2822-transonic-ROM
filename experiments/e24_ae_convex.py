"""E24: back-maps in the autoencoder latent space.

The AE + MLP route predicts a 10-D code z; besides the decoder, z is mapped back by blending the
training snapshots of its latent neighbours: convex weights (w >= 0, sum 1), the affine weights of
Mufti et al. and inverse-distance KNN. Tests whether the convex back-map keeps the AE accuracy while
staying inside the hull of real solutions (no negative Cf, no sub-vacuum Cp).
    RAE_SEED=0 python e24_ae_convex.py"""
import os

from _common import mach_bands, show

from rae_rom import data, pipeline
from rae_rom.backmap import ConvexBackmap, KNNBackmap
from rae_rom.backmap_mufti import MuftiBackmap

seed = int(os.environ.get("RAE_SEED", 0))
xy = data.surface_xy()
train, test = data.re_varied_pool()


class AELatentBackmaps(pipeline.Surrogates):
    """AE route only; the decoder plus neighbour back-maps fitted on the training AE codes."""

    def fit(self, train):
        super().fit(train)
        Y = self.stack.join(self._scale(train.cp, train.X), train.cf)
        self.ae_backmaps = {b.name: b().fit(self.ae.z, Y) for b in (ConvexBackmap, MuftiBackmap, KNNBackmap)}
        return self

    def predict(self, test):
        out = super().predict(test)
        X = self.features(test.X)
        z_pred = self.ae_mlp.predict(X)
        z_true = self.ae.encode(self.stack.join(self._scale(test.cp, test.X), test.cf))
        for name, bm in self.ae_backmaps.items():
            out[f"AE+MLP | {name}"] = self.stack.split(bm(z_pred))
            out[f"ceiling AE | {name}"] = self.stack.split(bm(z_true))
        return out

    def info(self):
        d = super().info()
        d.update({f"AE latent k, {n}": str(b.k) for n, b in self.ae_backmaps.items()})
        return d


model = AELatentBackmaps(routes=("ae",), seed=seed).fit(train)
runs = {tag: (model.predict(t), t) for tag, t in mach_bands(test).items()}
summary, _ = pipeline.evaluate(f"e24_ae_convex_s{seed}", runs, xy, info=model.info())
show(summary[summary.test == "all"])
