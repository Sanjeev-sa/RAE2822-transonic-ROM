"""Loaders for the four RAE2822 data sets.

RAE_DATA=v2 (default): all four sets come from data/v2 (fine mesh, converged, cfd/README.md).
RAE_DATA=v1          : the original files below.

base_train : 400 cases, Mach 0.6-0.8, Re 3-8e6, AoA 0-5   (CSV matrices)
base_test  : 100 cases, same ranges, held out              (CSV matrices)
sup297     : 297 cases, Mach 0.8-1.2, Re fixed 6.756e6      (surface VTU)
tra300     : 300 cases, Mach 0.75-1.2, Re 3-8e6             (surface VTU, 73 re-run)
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config
from .vtu import read_vtu


@dataclass
class FlowSet:
    name: str
    X: np.ndarray            # (n, 3) Mach, AoA, Re
    cp: np.ndarray           # (n, 451)
    cf: np.ndarray           # (n, 451) |Cf|
    ids: np.ndarray
    status: np.ndarray = field(default=None)
    source: np.ndarray = field(default=None)     # which data set each case comes from

    def __post_init__(self):
        if self.source is None:
            self.source = np.full(len(self.X), self.name, dtype=object)

    def __len__(self):
        return len(self.X)

    def subset(self, mask, name=None):
        return FlowSet(name or self.name, self.X[mask], self.cp[mask], self.cf[mask],
                       self.ids[mask], self.status[mask], self.source[mask])


def concat(sets, name):
    return FlowSet(name, *(np.concatenate([getattr(s, a) for s in sets])
                           for a in ("X", "cp", "cf", "ids", "status", "source")))


def _inputs(df):
    return df[list(config.INPUTS)].to_numpy(float)


def _from_csv(cp_file, cf_file, par_file, name):
    d = config.DATA / "base"
    cp = pd.read_csv(d / cp_file).drop(columns="x/c").to_numpy(float).T
    cf = pd.read_csv(d / cf_file).drop(columns="x/c").to_numpy(float).T
    par = pd.read_csv(d / par_file)
    par.columns = [c.lower() if c.lower() == "case" else c for c in par.columns]
    ids = par["case"].str.extract(r"(\d+)")[0].astype(int).to_numpy()
    assert len(par) == len(cp) == len(cf)
    return FlowSet(name, _inputs(par), cp, cf, ids, np.full(len(cp), "clean", dtype=object))


@lru_cache(None)
def _v2_all():
    d = config.DATA / "v2"
    cases = pd.read_csv(d / "cases.csv").set_index("id")
    z = np.load(d / "surface.npz")
    assert (cases.index.to_numpy() == z["ids"]).all()
    return cases, z["cp"], z["cf"]


def _from_v2(set_name, name, id_shift=0):
    cases, cp, cf = _v2_all()
    m = (cases["set"] == set_name).to_numpy()
    c = cases[m]
    return FlowSet(name, c[list(config.INPUTS)].to_numpy(float), cp[m], cf[m],
                   c.index.to_numpy() - id_shift, c["status"].to_numpy(object))


def validation_case9():
    """Cook et al. (1979) Case 9 conditions on the same mesh/solver, used only for validation."""
    return _from_v2("validation", "validation")


@lru_cache(None)
def base_train():
    if config.DATA_VERSION == "v2":
        return _from_v2("base_train", "base_train")
    return _from_csv("cp_surface.csv", "cf_surface.csv", "inputs_400.csv", "base_train")


@lru_cache(None)
def base_test():
    if config.DATA_VERSION == "v2":
        return _from_v2("base_test", "base_test", id_shift=400)   # ids 1-100, as in v1
    return _from_csv("cp_surface_test.csv", "cf_surface_test.csv", "parameters_100cases.csv", "base_test")


def _from_vtu(folder, pattern, inputs, status, name):
    cps, cfs = [], []
    for i in inputs.index:
        v = read_vtu(str(folder / pattern.format(i)))
        cps.append(v["Pressure_Coefficient"])
        cfs.append(np.linalg.norm(v["Skin_Friction_Coefficient"], axis=1))
    return FlowSet(name, _inputs(inputs), np.array(cps, float), np.array(cfs, float),
                   inputs.index.to_numpy(), np.asarray(status, dtype=object))


@lru_cache(None)
def sup297():
    if config.DATA_VERSION == "v2":
        return _from_v2("sup297", "sup297")
    d = config.DATA / "sup297"
    inp = pd.read_csv(d / "inputs.csv")
    inp.index = inp["case"].str.extract(r"(\d+)")[0].astype(int)
    conv = pd.read_csv(d / "convergence.csv").set_index("case")["conv"]
    status = np.where(conv.loc[inp.index].to_numpy(bool), "clean", "unconverged")
    return _from_vtu(d / "vtu", "Case_{}_surface_flow.vtu", inp, status, "sup297")


@lru_cache(None)
def tra300():
    if config.DATA_VERSION == "v2":
        return _from_v2("tra300", "tra300")
    d = config.DATA / "tra300"
    inp = pd.read_csv(d / "inputs.csv")
    inp.index = inp["case"].str.extract(r"(\d+)")[0].astype(int)
    st = pd.read_csv(d / "status.csv").set_index("id")["status"]
    return _from_vtu(d / "vtu", "CASE_{}_surface_flow.vtu", inp, st.loc[inp.index].to_numpy(), "tra300")


@lru_cache(None)
def surface_xy():
    v = read_vtu(str(config.DATA / "tra300" / "vtu" / "CASE_801_surface_flow.vtu"))
    return v["Points"][:, :2].astype(float)


@lru_cache(None)
def surface_sides():
    """Node indices of the upper and lower surface, each ordered from leading to trailing edge,
    found by walking the surface line cells from the trailing edge."""
    v = read_vtu(str(config.DATA / "tra300" / "vtu" / "CASE_801_surface_flow.vtu"))
    xy = v["Points"][:, :2].astype(float)
    nbrs = {}
    for a, b in v["connectivity"].reshape(-1, 2):
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)
    te, le = int(xy[:, 0].argmax()), int(xy[:, 0].argmin())
    sides = []
    for start in nbrs[te]:
        path, prev, cur = [te], te, start
        while cur != le:
            path.append(cur)
            nxt = [n for n in nbrs[cur] if n != prev]
            prev, cur = cur, nxt[0]
        path.append(le)
        sides.append(np.array(path[::-1]))
    sides.sort(key=lambda p: -xy[p, 1].mean())
    return sides[0], sides[1]


def all_sets():
    """base500 (test ids shifted to 401-500 so ids are unique), sup297, tra300"""
    t = base_test()
    t = FlowSet(t.name, t.X, t.cp, t.cf, t.ids + 400, t.status, t.source)
    b = concat([base_train(), t], "base500")
    b.source[:] = "base500"
    return [b, sup297(), tra300()]


def splits():
    """Fixed test ids per set (TEST_FRACTION of each set, seed SEED); written once to data/splits.json
    so that every experiment and every run uses the same test cases."""
    import json
    f = config.SPLIT_FILE
    if f.exists():
        return {k: np.array(v) for k, v in json.loads(f.read_text()).items()}
    rng = np.random.default_rng(config.SEED)
    out = {}
    for s in all_sets():
        if s.name == "base500":          # keep the original 100 held-out cases (ids 401-500), as in E1
            out[s.name] = s.ids[s.ids > 400]
            continue
        out[s.name] = np.sort(rng.choice(s.ids, int(round(len(s) * config.TEST_FRACTION)), replace=False))
    f.write_text(json.dumps({k: v.tolist() for k, v in out.items()}))
    return out


def train_test_pool(names=("base500", "sup297", "tra300")):
    """-> (train, test) pooled over base500, sup297 and tra300; FlowSet.source tells where each case is from."""
    sp = splits()
    tr, te = [], []
    for s in all_sets():
        if s.name not in names:
            continue
        m = np.isin(s.ids, sp[s.name])
        tr.append(s.subset(~m, s.name))
        te.append(s.subset(m, s.name))
    return concat(tr, "pool_train"), concat(te, "pool_test")


def re_varied_pool():
    """The 800 cases in which Mach, AoA and Re all vary (base500 + tra300): train 640, test 160."""
    return train_test_pool(("base500", "tra300"))
