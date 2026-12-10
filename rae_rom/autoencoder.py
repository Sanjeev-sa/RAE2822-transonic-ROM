"""Autoencoder latent space: a learned nonlinear encoder/decoder replaces ISOMAP + back-map.

Encoder 902 -> 512 -> 256 -> 64 -> AE_DIM, decoder the mirror image; ReLU, linear bottleneck.
The same 5x500 MLP then maps (Mach, AoA, Re) to the code, exactly as in the ISOMAP route.
"""
import numpy as np

from . import config


class TorchAE:
    def __init__(self, dim=config.AE_DIM, epochs=config.AE_EPOCHS, seed=config.SEED):
        self.dim, self.epochs, self.seed = dim, epochs, seed

    def _mlp(self, sizes):
        from torch import nn
        layers = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        return nn.Sequential(*layers[:-1])

    def fit(self, Y, val=None):
        """val = Y_val: validation reconstruction loss is recorded each epoch (history: train, val)."""
        import torch
        torch.manual_seed(self.seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean, self.std = Y.mean(0), Y.std(0) + 1e-8
        sizes = (Y.shape[1],) + config.AE_WIDTHS + (self.dim,)
        self.enc = self._mlp(sizes).to(self.dev)
        self.dec = self._mlp(sizes[::-1]).to(self.dev)
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(params, lr=config.AE_LR, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        T = torch.tensor((Y - self.mean) / self.std, dtype=torch.float32, device=self.dev)
        if val is not None:
            V = torch.tensor((val - self.mean) / self.std, dtype=torch.float32, device=self.dev)
        self.history = []
        for _ in range(self.epochs):
            perm = torch.randperm(len(T), device=self.dev)
            run = 0.0
            for k in range(0, len(T), config.MLP_BATCH):
                b = T[perm[k:k + config.MLP_BATCH]]
                opt.zero_grad()
                loss = ((self.dec(self.enc(b)) - b) ** 2).mean()
                loss.backward()
                opt.step()
                run += loss.item() * len(b)
            sched.step()
            v = np.nan
            if val is not None:
                with torch.no_grad():
                    v = ((self.dec(self.enc(V)) - V) ** 2).mean().item()
            self.history.append((run / len(T), v))
        self.z = self.encode(Y)
        return self

    def encode(self, Y):
        import torch
        with torch.no_grad():
            T = torch.tensor((Y - self.mean) / self.std, dtype=torch.float32, device=self.dev)
            return self.enc(T).cpu().numpy()

    def decode(self, z):
        import torch
        with torch.no_grad():
            out = self.dec(torch.tensor(z, dtype=torch.float32, device=self.dev)).cpu().numpy()
        return out * self.std + self.mean


class SklearnAE:
    """Fallback without torch: an MLPRegressor trained to reproduce its input, split at the bottleneck.
    (scikit-learn applies ReLU at the bottleneck too.)"""

    def __init__(self, dim=config.AE_DIM, epochs=config.AE_EPOCHS, seed=config.SEED):
        from sklearn.neural_network import MLPRegressor
        widths = config.AE_WIDTHS + (dim,) + config.AE_WIDTHS[::-1]
        self.n_enc = len(config.AE_WIDTHS) + 1
        self.model = MLPRegressor(hidden_layer_sizes=widths, learning_rate_init=config.AE_LR,
                                  batch_size=config.MLP_BATCH, max_iter=epochs, alpha=1e-6, tol=0,
                                  n_iter_no_change=epochs + 1, random_state=seed)

    def fit(self, Y):
        import warnings
        self.mean, self.std = Y.mean(0), Y.std(0) + 1e-8
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit((Y - self.mean) / self.std, (Y - self.mean) / self.std)
        self.z = self.encode(Y)
        return self

    def encode(self, Y):
        h = (Y - self.mean) / self.std
        for W, b in zip(self.model.coefs_[:self.n_enc], self.model.intercepts_[:self.n_enc]):
            h = np.maximum(h @ W + b, 0)
        return h

    def decode(self, z):
        h = z
        layers = list(zip(self.model.coefs_[self.n_enc:], self.model.intercepts_[self.n_enc:]))
        for i, (W, b) in enumerate(layers):
            h = h @ W + b
            if i < len(layers) - 1:
                h = np.maximum(h, 0)
        return h * self.std + self.mean


def autoencoder(**kw):
    try:
        import torch  # noqa: F401
        return TorchAE(**kw)
    except ImportError:
        return SklearnAE(**kw)
