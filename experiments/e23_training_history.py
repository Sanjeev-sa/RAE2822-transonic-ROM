"""E23  Training history, latent codes and prediction time of the surface ROM (seed 0).

90 % of the 640 training cases train, 10 % validate (only for the loss curves; the reported accuracy
comes from E14/E18/E21). Records per-epoch train and validation loss of the autoencoder, of the MLP
that predicts its latent code and of the direct MLP; saves the AE latent codes of all 640 training
cases; and times one prediction (single case, one CPU thread) for each route.
Writes results/e23_training_history/: loss_history.csv, latent.npz, timing.csv.
"""
import time

import numpy as np
import pandas as pd

from _common import show  # noqa: F401
from rae_rom import config, data
from rae_rom.autoencoder import autoencoder
from rae_rom.embed import PODEmbedding, Stacker
from rae_rom.regress import mlp

NAME = "e23_training_history"


def per_call(fn, x, reps=500):
    for _ in range(20):
        fn(x)
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(x)
        t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t))


def main():
    train, _ = data.re_varied_pool()
    rng = np.random.default_rng(config.SEED)
    val = np.zeros(len(train), bool)
    val[rng.choice(len(train), len(train) // 10, replace=False)] = True
    st = Stacker().fit(train.cp, train.cf)
    Y, X = st.join(train.cp, train.cf), train.X
    Ytr, Yva, Xtr, Xva = Y[~val], Y[val], X[~val], X[val]

    ae = autoencoder(seed=config.SEED).fit(Ytr, val=Yva)
    ztr, zva = ae.encode(Ytr), ae.encode(Yva)
    ae_mlp = mlp(seed=config.SEED).fit(Xtr, ztr, val=(Xva, zva))
    direct = mlp(seed=config.SEED).fit(Xtr, Ytr, val=(Xva, Yva))
    pod = PODEmbedding().fit(Ytr)
    pod_mlp = mlp(seed=config.SEED).fit(Xtr, pod.z, val=(Xva, pod.transform(Yva)))

    out = config.RESULTS / NAME
    out.mkdir(parents=True, exist_ok=True)
    cols = {}
    for name, m in (("ae", ae), ("ae_mlp", ae_mlp), ("direct", direct), ("pod_mlp", pod_mlp)):
        h = np.array(m.history)
        cols[f"{name}_train"], cols[f"{name}_val"] = h[:, 0], h[:, 1]
    pd.DataFrame(cols).rename_axis("epoch").reset_index().assign(epoch=lambda d: d.epoch + 1) \
        .to_csv(out / "loss_history.csv", index=False)
    np.savez(out / "latent.npz", z=ae.encode(Y), X=X, ids=train.ids, val=val)

    import torch
    torch.set_num_threads(1)
    x1 = X[:1]
    rows = [("AE + MLP", per_call(lambda x: ae.decode(ae_mlp.predict(x)), x1)),
            ("Direct MLP", per_call(direct.predict, x1)),
            ("POD + MLP", per_call(lambda x: pod.inverse(pod_mlp.predict(x)), x1))]
    pd.DataFrame(rows, columns=["route", "ms_per_case_1_thread"]).to_csv(out / "timing.csv", index=False)
    print(pd.DataFrame(rows, columns=["route", "ms per case"]).to_string(index=False))
    print(pd.read_csv(out / "loss_history.csv").tail(1).T)


if __name__ == "__main__":
    main()
