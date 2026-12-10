"""Latent -> field back-maps. Every back-map is fitted on the training latent coordinates z and
the stacked training snapshots Y, then maps a predicted z* to a full [Cp | Cf] snapshot."""
import numpy as np
from scipy.optimize import nnls
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler

from . import config


class Backmap:
    """Neighbour-weighted reconstruction  y* = sum_j w_j y_j  over the k nearest latent neighbours."""
    name = "base"
    k_candidates = config.KNN_CANDIDATES

    def __init__(self, k=None):
        self.k = k

    def fit(self, z, Y):
        self.z, self.Y = z, Y
        if self.k is None:
            self.k = tune_k(self, z, Y)
        return self

    def weights(self, zq, Zk):
        raise NotImplementedError

    def __call__(self, Zq):
        d = np.linalg.norm(Zq[:, None] - self.z[None], axis=2)
        idx = np.argsort(d, 1)[:, :self.k]
        out = np.empty((len(Zq), self.Y.shape[1]))
        for i, zq in enumerate(Zq):
            out[i] = self.weights(zq, self.z[idx[i]]) @ self.Y[idx[i]]
        return out


def tune_k(bm, z, Y, folds=5):
    """Pick k on the training set only: map the held-out fold's own latent coordinates back."""
    cv = KFold(folds, shuffle=True, random_state=config.SEED)
    best, best_err = None, np.inf
    for k in bm.k_candidates:
        err = 0.0
        for a, b in cv.split(z):
            trial = type(bm)(k=k)
            trial.z, trial.Y = z[a], Y[a]
            err += ((trial(z[b]) - Y[b]) ** 2).mean()
        if err < best_err:
            best, best_err = k, err
    return best


class KNNBackmap(Backmap):
    name = "KNN (inverse distance, k by CV)"

    def weights(self, zq, Zk):
        w = 1.0 / np.maximum(np.linalg.norm(Zk - zq, axis=1), 1e-12)
        return w / w.sum()


class IDWBackmap(Backmap):
    name = "IDW 1/(d+0.1)^4"
    k_candidates = (5, 7, 10)

    def weights(self, zq, Zk):
        w = (np.linalg.norm(Zk - zq, axis=1) + config.IDW_EPS) ** -config.IDW_POWER
        return w / w.sum()


class ConvexBackmap(Backmap):
    """Same objective as Mufti Eq. 7 but with w >= 0, so the result stays inside the convex hull of
    the neighbours and cannot overshoot a shock (no negative weights)."""
    name = "Convex (Eq. 7 with w >= 0)"
    k_candidates = config.MUFTI_K_CANDIDATES

    def weights(self, zq, Zk, big=1e3):
        D = (zq[None] - Zk).T
        d = np.linalg.norm(D, axis=0)
        c = (d / d.max()) ** config.MUFTI_GAMMA
        A = np.vstack([D, np.diag(np.sqrt(config.MUFTI_EPS * c)), big * np.ones((1, len(d)))])
        b = np.r_[np.zeros(D.shape[0] + len(d)), big]
        w, _ = nnls(A, b)
        return w / w.sum()


class KRRBackmap:
    """Global kernel-ridge map z -> y (RBF), hyper-parameters by 5-fold CV on the training set."""
    name = "KRR (RBF)"

    def fit(self, z, Y):
        self.sz, self.mean = StandardScaler().fit(z), Y.mean(0)
        grid = {"alpha": [1e-6, 1e-4, 1e-2, 1e-1], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3]}
        self.gs = GridSearchCV(KernelRidge(kernel="rbf"), grid,
                               cv=KFold(5, shuffle=True, random_state=config.SEED)).fit(self.sz.transform(z), Y - self.mean)
        self.k = self.gs.best_params_
        return self

    def __call__(self, Zq):
        return self.gs.predict(self.sz.transform(Zq)) + self.mean
