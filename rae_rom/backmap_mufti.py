"""Back-map of Mufti, Perron & Mavris (arXiv 2412.12088), Eq. 6-8, as written in the paper.

    y* = sum_j w_j y_j                                                      (6)
    min_w || z* - sum_j w_j z_j ||^2 + eps * sum_j c_j w_j^2,  sum_j w_j = 1  (7)
    c_j = ( ||z* - z_j|| / max_i ||z* - z_i|| )^gamma                       (8)

eps = 0.1 and gamma = 4 (taken by the authors from Franz et al.). The paper does not give k,
so k is chosen by cross-validation on the training set. Weights may be negative (affine).
"""
import numpy as np

from . import config
from .backmap import Backmap


def mufti_weights(zq, Zk, eps=config.MUFTI_EPS, gamma=config.MUFTI_GAMMA):
    D = zq[None] - Zk                       # because sum w = 1:  z* - sum w z = sum w (z* - z_j)
    d = np.linalg.norm(D, axis=1)
    c = (d / d.max()) ** gamma
    A = D @ D.T + eps * np.diag(c + 1e-12)
    v = np.linalg.solve(A, np.ones(len(Zk)))
    return v / v.sum()


class MuftiBackmap(Backmap):
    name = "Mufti (affine, Eq. 6-8)"
    k_candidates = config.MUFTI_K_CANDIDATES

    def weights(self, zq, Zk):
        return mufti_weights(zq, Zk)
