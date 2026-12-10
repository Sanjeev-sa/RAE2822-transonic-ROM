"""E25: POD modes of the near-field [Cp | Mach] snapshots (640 training cases), for the mode figure.
Writes results/e25_field_modes/modes.npz: mean field, first 6 modes (Cp and Mach parts), all singular values,
node coordinates and triangles. Needs data/v2/fields.npz (E22)."""
import numpy as np

from _common import show  # noqa: F401

from rae_rom import config, data

NAME = "e25_field_modes"


def main():
    f = np.load(config.DATA / "v2" / "fields.npz")
    train, _ = data.re_varied_pool()
    row = {int(i): k for k, i in enumerate(f["ids"])}
    r = [row[int(i)] for i in train.ids if int(i) in row]
    cp, mach = f["cp"][r].astype(float), f["mach"][r].astype(float)
    s_cp, s_m = cp.std(), mach.std()
    Y = np.hstack([cp / s_cp, mach / s_m])
    mean = Y.mean(0)
    u, s, vt = np.linalg.svd(Y - mean, full_matrices=False)
    n = cp.shape[1]
    modes = vt[:6]
    out = config.RESULTS / NAME
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "modes.npz", xy=f["xy"], tri=f["tri"], sigma=s, mean_cp=mean[:n] * s_cp,
                        mean_mach=mean[n:] * s_m, mode_cp=modes[:, :n], mode_mach=modes[:, n:])
    e = np.cumsum(s ** 2) / (s ** 2).sum()
    print("energy of 1, 3, 6, 15 modes:", [round(float(e[k]), 4) for k in (0, 2, 5, 14)])


if __name__ == "__main__":
    main()
