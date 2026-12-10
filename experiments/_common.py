import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

pd.set_option("display.width", 220)
COLS = ["test", "method", "cp_median", "cf_median", "CL_abs_median", "CD_counts_median", "CM_abs_median", "detect_rate",
        "loc_err_chord_pct_median", "jump_err_pct_median", "mufti_E_hat_cp_pct", "mufti_E_sl_pct", "mufti_E_ss_pct"]


def mach_bands(test):
    """The test sets used for the Re-varied pool: all, three Mach bands, converged only."""
    M = test.X[:, 0]
    return {"all": test, "M<0.8": test.subset(M < 0.8), "0.8<=M<1": test.subset((M >= 0.8) & (M < 1)),
            "M>=1": test.subset(M >= 1), "converged only": test.subset(test.status == "clean")}


def show(summary):
    print(summary[[c for c in COLS if c in summary]].round(2).to_string(index=False))
