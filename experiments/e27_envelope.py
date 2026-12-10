"""E27  Neighbour envelope of the convex back-map as an error indicator.

ISOMAP + MLP with the convex back-map is refitted on the surface (same split as E14; seed from --seed). For each
test case the k neighbours and their weights are stored, with the pointwise envelope [min, max] of the
neighbours' Cp and Cf. Since the convex prediction lies inside this envelope at every node, its width is
a free, per-node indicator of how far the blend may be from the truth.
Writes results/e27_envelope/ (seed 0) or results/e27_envelope_s<seed>/.
"""
import argparse
import os
import time

import numpy as np

from _common import show  # noqa: F401
from rae_rom import config, data
from rae_rom.backmap import ConvexBackmap
from rae_rom.metrics import rel_l2
from rae_rom.pipeline import Surrogates

NAME = "e27_envelope"


def main(seed):
    t0 = time.time()
    train, test = data.re_varied_pool()
    sur = Surrogates(routes=("isomap",), backmaps=(ConvexBackmap,), seed=seed).fit(train)
    bm = sur.backmaps[ConvexBackmap.name]
    z = sur.iso_mlp.predict(sur.features(test.X))
    d = np.linalg.norm(z[:, None] - bm.z[None], axis=2)
    nb = np.argsort(d, 1)[:, :bm.k]
    W = np.array([bm.weights(z[i], bm.z[nb[i]]) for i in range(len(z))])
    out = {}
    for f in ("cp", "cf"):
        A = getattr(train, f)[nb]                       # (n_test, k, nodes)
        out[f] = np.einsum("ij,ijk->ik", W, A)
        out[f + "_lo"], out[f + "_hi"] = A.min(1), A.max(1)
    e = rel_l2(test.cp, out["cp"])
    print(f"seed {seed}: convex Cp median {np.median(e):.2f} %, k = {bm.k}, {time.time() - t0:.0f} s")
    res = config.RESULTS / (NAME if seed == 0 else f"{NAME}_s{seed}")
    res.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(res / "envelope.npz", ids=test.ids, X=test.X, z=z, nb=nb, W=W, z_train=bm.z, **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=int(os.environ.get("RAE_SEED", 0)))
    main(ap.parse_args().seed)
