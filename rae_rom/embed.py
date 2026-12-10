"""Reduced coordinates for the stacked [Cp | Cf] snapshot."""
import numpy as np
from sklearn.manifold import Isomap

from . import config


class Stacker:
    """Puts Cp and Cf side by side, each divided by its own std, so one latent space carries both."""

    def fit(self, cp, cf):
        self.s_cp, self.s_cf, self.n = cp.std(), cf.std(), cp.shape[1]
        return self

    def join(self, cp, cf):
        return np.hstack([cp / self.s_cp, cf / self.s_cf])

    def split(self, Y):
        return Y[:, :self.n] * self.s_cp, Y[:, self.n:] * self.s_cf


class IsomapEmbedding:
    def __init__(self, dim=config.ISO_DIM, neighbours=config.ISO_NEIGHBOURS):
        self.model = Isomap(n_neighbors=neighbours, n_components=dim)

    def fit(self, Y):
        self.z = self.model.fit_transform(Y)
        return self

    def transform(self, Y):
        return self.model.transform(Y)


class PODEmbedding:
    def __init__(self, modes=config.POD_MODES):
        self.modes = modes

    def fit(self, Y):
        self.mean = Y.mean(0)
        _, s, vt = np.linalg.svd(Y - self.mean, full_matrices=False)
        self.basis = vt[:self.modes]
        self.energy = (s[:self.modes] ** 2).sum() / (s ** 2).sum()
        self.z = self.transform(Y)
        return self

    def transform(self, Y):
        return (Y - self.mean) @ self.basis.T

    def inverse(self, z):
        return z @ self.basis + self.mean
