"""Input -> latent regressors: the 5x500 MLP and a Kriging (GP) baseline."""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler

from . import config


class Scaled:
    """Standardises inputs and targets around any regressor with fit/predict."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, Z, val=None):
        self.sx, self.sz = StandardScaler().fit(X), StandardScaler().fit(Z)
        kw = {} if val is None else {"val": (self.sx.transform(val[0]), self.sz.transform(val[1]))}
        self.model.fit(self.sx.transform(X), self.sz.transform(Z), **kw)
        return self

    @property
    def history(self):
        return getattr(self.model, "history", None)

    def predict(self, X):
        Z = self.model.predict(self.sx.transform(X))
        return self.sz.inverse_transform(Z.reshape(len(X), -1))


class TorchMLP:
    """ReLU MLP, Adam + cosine schedule, mini-batch 32 (same set-up as the thesis runs)."""

    def __init__(self, epochs=config.MLP_EPOCHS, seed=config.SEED):
        self.epochs, self.seed = epochs, seed

    def fit(self, X, Z, val=None):
        """val = (X_val, Z_val): validation loss is recorded each epoch (history: train, val)."""
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        layers, n_in = [], X.shape[1]
        for _ in range(config.MLP_LAYERS):
            layers += [nn.Linear(n_in, config.MLP_WIDTH), nn.ReLU()]
            n_in = config.MLP_WIDTH
        self.net = nn.Sequential(*layers, nn.Linear(n_in, Z.shape[1])).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=config.MLP_LR, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        Xt = torch.tensor(X, dtype=torch.float32, device=self.dev)
        Zt = torch.tensor(Z, dtype=torch.float32, device=self.dev)
        if val is not None:
            Xv, Zv = (torch.tensor(a, dtype=torch.float32, device=self.dev) for a in val)
        self.history = []
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), device=self.dev)
            run = 0.0
            for k in range(0, len(Xt), config.MLP_BATCH):
                b = perm[k:k + config.MLP_BATCH]
                opt.zero_grad()
                loss = ((self.net(Xt[b]) - Zt[b]) ** 2).mean()
                loss.backward()
                opt.step()
                run += loss.item() * len(b)
            sched.step()
            v = np.nan
            if val is not None:
                with torch.no_grad():
                    v = ((self.net(Xv) - Zv) ** 2).mean().item()
            self.history.append((run / len(Xt), v))
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor(X, dtype=torch.float32, device=self.dev)).cpu().numpy()


class SklearnMLP:
    """Same architecture in scikit-learn; used when torch is not installed."""

    def __init__(self, epochs=config.MLP_EPOCHS, seed=config.SEED):
        from sklearn.neural_network import MLPRegressor
        self.model = MLPRegressor(hidden_layer_sizes=(config.MLP_WIDTH,) * config.MLP_LAYERS, learning_rate_init=config.MLP_LR,
                                  batch_size=config.MLP_BATCH, max_iter=epochs, alpha=1e-6, tol=0,
                                  n_iter_no_change=epochs + 1, random_state=seed)

    def fit(self, X, Z):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X, Z)
        return self

    def predict(self, X):
        return self.model.predict(X)


def mlp(**kw):
    try:
        import torch  # noqa: F401
        return Scaled(TorchMLP(**kw))
    except ImportError:
        return Scaled(SklearnMLP(**kw))


def kriging(n_inputs):
    kernel = (ConstantKernel(1.0, (1e-2, 1e3)) * RBF(np.ones(n_inputs), (0.05, 50))
              + WhiteKernel(1e-4, (1e-9, 1e-1)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=3, random_state=config.SEED)
    return Scaled(gp)
