"""Fit every surrogate on one training set and score it on one or more test sets."""
import json
import time

import numpy as np
import pandas as pd

from . import config, forces, metrics, metrics_mufti
from .backmap import ConvexBackmap, IDWBackmap, KNNBackmap, KRRBackmap
from .autoencoder import autoencoder
from .backmap_mufti import MuftiBackmap
from .embed import IsomapEmbedding, PODEmbedding, Stacker
from .regress import kriging, mlp

BACKMAPS = (KNNBackmap, IDWBackmap, KRRBackmap, ConvexBackmap, MuftiBackmap)


def beta(mach):
    """Prandtl-Glauert / Ackeret factor sqrt|1 - M^2| (floored, it vanishes at M = 1)."""
    return np.maximum(np.sqrt(np.abs(1 - mach ** 2)), 0.05)


class Surrogates:
    """inputs="raw": (Mach, AoA, Re)[cols];  inputs="pg": (Mach, beta, AoA, log10 Re).
    pg_target=True: the ROM is built on beta*Cp (Prandtl-Glauert scaled), divided by beta afterwards."""

    ROUTES = ("isomap", "pod", "ae", "direct")

    def __init__(self, cols=(0, 1, 2), epochs=config.MLP_EPOCHS, backmaps=BACKMAPS, pod=True, seed=config.SEED,
                 inputs="raw", pg_target=False, routes=("isomap", "pod")):
        self.cols, self.epochs, self.backmap_types, self.seed = list(cols), epochs, backmaps, seed
        self.inputs, self.pg_target = inputs, pg_target
        self.routes = tuple(r for r in routes if r != "pod" or pod)
        self.pod = "pod" in self.routes

    def features(self, X):
        if self.inputs == "raw":
            return X[:, self.cols]
        f = [X[:, 0], beta(X[:, 0]), X[:, 1]] + ([np.log10(X[:, 2])] if 2 in self.cols else [])
        return np.column_stack(f)

    def _scale(self, cp, X):
        return cp * beta(X[:, 0])[:, None] if self.pg_target else cp

    def _unscale(self, cp, X):
        return cp / beta(X[:, 0])[:, None] if self.pg_target else cp

    def fit(self, train):
        t0 = time.time()
        X = self.features(train.X)
        cp = self._scale(train.cp, train.X)
        self.stack = Stacker().fit(cp, train.cf)
        Y = self.stack.join(cp, train.cf)

        self.backmaps = {}
        if "isomap" in self.routes:
            self.iso = IsomapEmbedding().fit(Y)
            self.iso_mlp = mlp(epochs=self.epochs, seed=self.seed).fit(X, self.iso.z)
            self.backmaps = {b.name: b().fit(self.iso.z, Y) for b in self.backmap_types}
        if "ae" in self.routes:
            self.ae = autoencoder(seed=self.seed).fit(Y)
            self.ae_mlp = mlp(epochs=self.epochs, seed=self.seed).fit(X, self.ae.z)
        if "direct" in self.routes:
            self.direct = mlp(epochs=self.epochs, seed=self.seed).fit(X, Y)
        if self.pod:
            self.podm = PODEmbedding().fit(Y)
            self.pod_mlp = mlp(epochs=self.epochs, seed=self.seed).fit(X, self.podm.z)
            self.pod_gp = kriging(X.shape[1]).fit(X, self.podm.z)
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, test):
        """-> {method: (cp, cf)} including the latent ceiling (true latent -> back-map)."""
        X = self.features(test.X)
        Y_true = self.stack.join(self._scale(test.cp, test.X), test.cf)
        out = {}
        if "isomap" in self.routes:
            z_pred = self.iso_mlp.predict(X)
            z_true = self.iso.transform(Y_true)
            for name, bm in self.backmaps.items():
                out[f"ISOMAP+MLP | {name}"] = self.stack.split(bm(z_pred))
                out[f"ceiling | {name}"] = self.stack.split(bm(z_true))
        if "ae" in self.routes:
            out["AE+MLP | decoder"] = self.stack.split(self.ae.decode(self.ae_mlp.predict(X)))
            out["ceiling | decoder"] = self.stack.split(self.ae.decode(self.ae.encode(Y_true)))
        if "direct" in self.routes:
            out["Direct MLP"] = self.stack.split(self.direct.predict(X))
        if self.pod:
            out["ceiling | POD projection"] = self.stack.split(self.podm.inverse(self.podm.transform(Y_true)))
            out["POD+MLP"] = self.stack.split(self.podm.inverse(self.pod_mlp.predict(X)))
            out["POD+Kriging"] = self.stack.split(self.podm.inverse(self.pod_gp.predict(X)))
        return {k: (self._unscale(cp, test.X), cf) for k, (cp, cf) in out.items()}

    def info(self):
        d = {name: str(bm.k) for name, bm in self.backmaps.items()}
        d["routes"] = list(self.routes)
        d["inputs"], d["pg_target"] = self.inputs, self.pg_target
        if self.pod:
            d["POD energy"] = round(float(self.podm.energy), 5)
        d["fit_seconds"] = round(self.fit_seconds, 1)
        return d


def force_errors(test, cp, cf):
    t = forces.coefficients(test.cp, test.cf, test.X[:, 1])
    p = forces.coefficients(cp, cf, test.X[:, 1])
    dCL, dCD, dCM = (np.abs(a - b) for a, b in zip(p, t))
    return dict(CL_abs_median=float(np.median(dCL)), CD_rel_pct_median=float(100 * np.median(dCD / np.abs(t[1]))),
                CD_counts_median=float(1e4 * np.median(dCD)), CM_abs_median=float(np.median(dCM))), (dCL, dCD, dCM)


def score(preds, test, xy, tag):
    rows, per = [], []
    mach = test.X[:, 0]
    for method, (cp, cf) in preds.items():
        f, e_cp, e_cf = metrics.field_table(test.cp, cp, test.cf, cf, xy)
        s, has = metrics.shock_table(test.cp, cp, mach, xy)
        m = metrics_mufti.table(test.cp, cp, test.cf, cf, has, xy)
        fe, (dCL, dCD, dCM) = force_errors(test, cp, cf)
        rows.append(dict(test=tag, method=method, n=len(test), **f, **fe, **s, **m))
        per.append(pd.DataFrame(dict(test=tag, method=method, id=test.ids, Mach=test.X[:, 0], AOA=test.X[:, 1],
                                     Re=test.X[:, 2], status=test.status, source=test.source, err_cp=e_cp, err_cf=e_cf, shock=has,
                                     dCL=dCL, dCD=dCD, dCM=dCM)))
    return pd.DataFrame(rows), pd.concat(per)


class SplitInputs:
    """Cp from (Mach, AoA) only, Cf from (Mach, AoA, Re): two surrogates, each keeps its own block.
    Motivated by E2, where dropping Re lowered the Cp error but raised the Cf error."""

    def __init__(self, **kw):
        kw.pop("cols", None)
        self.cp_model, self.cf_model = Surrogates(cols=(0, 1), **kw), Surrogates(cols=(0, 1, 2), **kw)

    def fit(self, train):
        self.cp_model.fit(train)
        self.cf_model.fit(train)
        return self

    def predict(self, test):
        a, b = self.cp_model.predict(test), self.cf_model.predict(test)
        return {f"SPLIT {k}": (a[k][0], b[k][1]) for k in a}

    def info(self):
        return {"cp model (Mach, AoA)": self.cp_model.info(), "cf model (Mach, AoA, Re)": self.cf_model.info()}


def run(name, train, tests, xy, registered=False, split=False, **kw):
    """Fit on `train`, score on every set in `tests` (dict tag -> FlowSet), write results/<name>/."""
    out = config.RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    if registered:
        model = RegisteredSurrogates(xy, **kw)
    else:
        model = SplitInputs(**kw) if split else Surrogates(**kw)
    model.fit(train)
    summ, per = [], []
    for tag, test in tests.items():
        preds = model.predict(test)
        s, p = score(preds, test, xy, tag)
        summ.append(s)
        per.append(p)
        np.savez_compressed(out / f"pred_{tag}.npz", ids=test.ids,
                            **{k.replace(" ", "").replace("|", "__"): np.hstack(v) for k, v in preds.items()})
    summ, per = pd.concat(summ), pd.concat(per)
    summ.to_csv(out / "summary.csv", index=False)
    per.to_csv(out / "per_case.csv", index=False)
    (out / "model_info.json").write_text(json.dumps(dict(train=train.name, n_train=len(train), **model.info()), indent=2))
    return summ, per, model


class RegisteredSurrogates(Surrogates):
    """Same surrogates, built on shock-registered fields; the shock position is regressed separately (Kriging)."""

    def __init__(self, xy, **kw):
        super().__init__(**kw)
        from .register import ShockRegistration
        self.reg = ShockRegistration(xy)

    def fit(self, train):
        from .data import FlowSet
        xs = self.reg.fit(train.cp, train.X[:, 0])
        self.xs_model = kriging(self.features(train.X).shape[1]).fit(self.features(train.X), xs[:, None])
        warped = FlowSet(train.name, train.X, self.reg.warp(train.cp, xs), self.reg.warp(train.cf, xs),
                         train.ids, train.status)
        return super().fit(warped)

    def predict(self, test):
        from .data import FlowSet
        xs_true = self.reg.effective(self.reg.shock_positions(test.cp, test.X[:, 0]))
        xs_pred = self.xs_model.predict(self.features(test.X))[:, 0]
        warped = FlowSet(test.name, test.X, self.reg.warp(test.cp, xs_true), self.reg.warp(test.cf, xs_true),
                         test.ids, test.status)
        out = {}
        for name, (cp, cf) in super().predict(warped).items():
            xs = xs_true if name.startswith("ceiling") else xs_pred
            out["REG " + name] = (self.reg.unwarp(cp, xs), self.reg.unwarp(cf, xs))
        return out


def evaluate(name, runs, xy, info=None):
    """Score predictions made outside Surrogates. runs: {tag: (preds dict, test FlowSet)}; writes results/<name>/."""
    out = config.RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    summ, per = [], []
    for tag, (preds, test) in runs.items():
        s, p = score(preds, test, xy, tag)
        summ.append(s)
        per.append(p)
        np.savez_compressed(out / f"pred_{tag}.npz", ids=test.ids,
                            **{k.replace(" ", "").replace("|", "__"): np.hstack(v) for k, v in preds.items()})
    summ, per = pd.concat(summ), pd.concat(per)
    summ.to_csv(out / "summary.csv", index=False)
    per.to_csv(out / "per_case.csv", index=False)
    if info:
        (out / "model_info.json").write_text(json.dumps(info, indent=2, default=str))
    return summ, per
