"""Non-ML reduced-order models from the literature, used as baselines.

LocalPODRegime  : local POD + Kriging per flow regime (after Dupuis, Jouhaud & Sagaut). Training cases are
                  labelled subsonic-without-shock / with-shock / supersonic by the shock sensor; a K-nearest-
                  neighbour classifier in input space assigns each new case to a regime.
IsomapLocalLLE  : global ISOMAP + RBF, then local LLE around the prediction + local RBF + NPBM inverse mapping
                  (after Li & Song, Phys. Fluids 36, 087117, 2024).
Both work on the stacked [Cp | Cf] snapshot used everywhere else.
"""
import numpy as np
from scipy.interpolate import RBFInterpolator
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from . import config
from .backmap_mufti import mufti_weights
from .embed import IsomapEmbedding, PODEmbedding, Stacker
from .regress import kriging
from .shock import detect, upper_surface


def _inputs(X):
    return np.column_stack([X[:, 0], X[:, 1], np.log10(X[:, 2])])


class LocalPODRegime:
    name = "Local POD+Kriging (regime)"

    def fit(self, train, xy):
        up, x = upper_surface(xy)
        M = train.X[:, 0]
        shock = np.array([detect(c, m, up, x)[0] for c, m in zip(train.cp, M)])
        self.label = np.where(M >= 1, 2, np.where(shock, 1, 0))
        self.sx = StandardScaler().fit(_inputs(train.X))
        self.clf = KNeighborsClassifier(5).fit(self.sx.transform(_inputs(train.X)), self.label)
        self.stack = Stacker().fit(train.cp, train.cf)
        Y = self.stack.join(train.cp, train.cf)
        self.local = {}
        for r in np.unique(self.label):
            m = self.label == r
            pod = PODEmbedding(min(config.POD_MODES, m.sum() - 1)).fit(Y[m])
            self.local[r] = (pod, kriging(3).fit(_inputs(train.X[m]), pod.z))
        return self

    def __call__(self, X):
        r = self.clf.predict(self.sx.transform(_inputs(X)))
        Y = np.zeros((len(X), 2 * self.stack.n))
        for k in np.unique(r):
            pod, gp = self.local[k]
            Y[r == k] = pod.inverse(gp.predict(_inputs(X[r == k])))
        return self.stack.split(Y)


class IsomapLocalLLE:
    name = "ISOMAP-Local LLE (Li & Song)"

    def __init__(self, n_local=30, k_lle=10, d_local=2, n_inverse=5):
        self.n_local, self.k_lle, self.d_local, self.n_inverse = n_local, k_lle, d_local, n_inverse

    def fit(self, train, xy=None):
        self.stack = Stacker().fit(train.cp, train.cf)
        self.Y = self.stack.join(train.cp, train.cf)
        self.iso = IsomapEmbedding().fit(self.Y)
        self.sx = StandardScaler().fit(_inputs(train.X))
        self.P = self.sx.transform(_inputs(train.X))
        self.rbf = RBFInterpolator(self.P, self.iso.z, kernel="thin_plate_spline", smoothing=1e-3)
        return self

    def __call__(self, X):
        Pq = self.sx.transform(_inputs(X))
        zq = self.rbf(Pq)
        out = np.empty((len(X), self.Y.shape[1]))
        for i in range(len(X)):
            near = np.argsort(np.linalg.norm(self.iso.z - zq[i], axis=1))[:self.n_local]
            lle = LocallyLinearEmbedding(n_neighbors=self.k_lle, n_components=self.d_local,
                                         random_state=config.SEED).fit(self.Y[near])
            yl = lle.embedding_
            loc = RBFInterpolator(self.P[near], yl, kernel="thin_plate_spline", smoothing=1e-3)(Pq[i:i + 1])[0]
            nn = np.argsort(np.linalg.norm(yl - loc, axis=1))[:self.n_inverse]
            w = mufti_weights(loc, yl[nn])
            out[i] = w @ self.Y[near][nn]
        return self.stack.split(out)
