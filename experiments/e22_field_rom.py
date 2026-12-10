"""E22  Field ROM: the same pipelines on the near-field Mach and Cp (~40,000 nodes) instead of the surface.

POD + MLP, POD + Kriging, AE + MLP and the direct MLP are trained on the field snapshots [Cp | Mach].
The ISOMAP route is lifted instead of retrained: the convex weights found by the surface ROM are applied
to the training flow fields of the same neighbours, so the predicted field is a convex blend of real
RANS solutions (Mach >= 0 everywhere by construction).

Same 640 / 160 split as the surface ROM. Writes results/e22_field_rom/: summary.csv, per_case.csv,
model_info.json and pred_fields.npz (test-case truth and predictions, float16) for the contour figures.
Needs data/v2/fields.npz (cfd/tools/extract_fields.py; run here if missing).
"""
import json
import runpy
import time

import numpy as np
import pandas as pd

from _common import show  # noqa: F401  (puts the package on the path)
from rae_rom import config, data
from rae_rom.backmap import ConvexBackmap
from rae_rom.metrics import rel_l2
from rae_rom.pipeline import Surrogates

NAME = "e22_field_rom"
FIELDS = config.DATA / "v2" / "fields.npz"


def field_sets(train, test, f):
    """surface FlowSets -> field FlowSets on the same cases (cp = field Cp, cf = field Mach)"""
    row = {int(i): k for k, i in enumerate(f["ids"])}

    def one(s):
        ok = np.array([int(i) in row for i in s.ids])
        if not ok.all():
            print(f"{s.name}: {(~ok).sum()} cases without a field are dropped")
        s = s.subset(ok)
        r = [row[int(i)] for i in s.ids]
        return s, data.FlowSet(s.name + "_field", s.X, f["cp"][r], f["mach"][r], s.ids, s.status, s.source)
    return one(train) + one(test)


def lifted_convex(train_s, test_s, train_f):
    """ISOMAP + MLP on the surface; its convex weights blend the training fields"""
    sur = Surrogates(routes=("isomap",), backmaps=(ConvexBackmap,), seed=config.SEED).fit(train_s)
    bm = sur.backmaps[ConvexBackmap.name]
    z = sur.iso_mlp.predict(sur.features(test_s.X))
    d = np.linalg.norm(z[:, None] - bm.z[None], axis=2)
    nb = np.argsort(d, 1)[:, :bm.k]
    W = np.array([bm.weights(z[i], bm.z[nb[i]]) for i in range(len(z))])
    blend = lambda A: np.einsum("ij,ijk->ik", W, A[nb])
    return blend(train_f.cp), blend(train_f.cf), bm.k


def main():
    t0 = time.time()
    if not FIELDS.exists():
        runpy.run_path(str(config.ROOT / "cfd" / "tools" / "extract_fields.py"), run_name="__main__")
    f = np.load(FIELDS)
    train_s, test_s = data.re_varied_pool()
    train_s, train_f, test_s, test_f = field_sets(train_s, test_s, f)
    print(f"train {len(train_f)}, test {len(test_f)}, nodes {train_f.cp.shape[1]}", flush=True)

    sur = Surrogates(routes=("pod", "ae", "direct"), seed=config.SEED).fit(train_f)
    preds = {k: v for k, v in sur.predict(test_f).items() if not k.startswith("ceiling | decoder")}
    cpc, mc, k = lifted_convex(train_s, test_s, train_f)
    preds["ISOMAP+MLP | Convex, lifted from the surface ROM"] = (cpc, mc)

    out = config.RESULTS / NAME
    out.mkdir(parents=True, exist_ok=True)
    M = test_f.X[:, 0]
    bands = {"all": M > 0, "M<0.8": M < 0.8, "0.8<=M<1": (M >= 0.8) & (M < 1), "M>=1": M >= 1}
    rows, per = [], []
    for name, (cp, mach) in preds.items():
        e_m, e_cp = rel_l2(test_f.cf, mach), rel_l2(test_f.cp, cp)
        per.append(pd.DataFrame(dict(method=name, id=test_f.ids, Mach=M, AOA=test_f.X[:, 1], Re=test_f.X[:, 2],
                                     err_mach=e_m, err_cp=e_cp, mach_negative=(mach < 0).sum(1))))
        for b, m in bands.items():
            rows.append(dict(test=b, method=name, n=int(m.sum()), mach_median=float(np.median(e_m[m])),
                             cp_median=float(np.median(e_cp[m])), mach_p90=float(np.percentile(e_m[m], 90)),
                             cp_p90=float(np.percentile(e_cp[m], 90)), mach_negative_nodes=int((mach[m] < 0).sum())))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.concat(per).to_csv(out / "per_case.csv", index=False)
    h16 = lambda a: a.astype(np.float16)
    keys = {"AE+MLP | decoder": "ae", "Direct MLP": "direct", "POD+MLP": "pod", "POD+Kriging": "krig",
            "ceiling | POD projection": "pod_ceiling", "ISOMAP+MLP | Convex, lifted from the surface ROM": "convex"}
    arrays = {f"{v}_{q}": h16(preds[k][i]) for k, v in keys.items() if k in preds for i, q in ((0, "cp"), (1, "mach"))}
    np.savez_compressed(out / "pred_fields.npz", ids=test_f.ids, X=test_f.X, xy=f["xy"], tri=f["tri"],
                        cfd_cp=h16(test_f.cp), cfd_mach=h16(test_f.cf), **arrays)
    info = sur.info()
    info.update(nodes=int(train_f.cp.shape[1]), convex_k=int(k), seconds=round(time.time() - t0, 1),
                note="field = near field x/c in [-0.5, 2], y/c in [-1, 1]; snapshot [Cp | Mach]")
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(pd.DataFrame(rows)[lambda d: d.test == "all"][["method", "mach_median", "cp_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
