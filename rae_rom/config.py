"""Settings shared by every experiment. Change values here, not inside the scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# v2 = fine mesh (y+ < 1), converged (cfd/README.md); v1 = original laptop runs
DATA_VERSION = os.environ.get("RAE_DATA", "v2")
RESULTS = ROOT / ("results" if DATA_VERSION == "v1" else f"results_{DATA_VERSION}")

SEED = 0
INPUTS = ("Mach", "AOA", "Re")          # column order of every input matrix

# ISOMAP
ISO_NEIGHBOURS = 10
ISO_DIM = 10

# POD
POD_MODES = 15

# MLP (5 x 500, as in Mufti et al.)
MLP_LAYERS = 5
MLP_WIDTH = 500
MLP_LR = 1e-3
MLP_BATCH = 32
MLP_EPOCHS = int(os.environ.get("RAE_EPOCHS", 3000))

# back-maps
KNN_CANDIDATES = (1, 2, 3, 4, 5, 7, 10)
MUFTI_EPS = 0.1                         # epsilon in Eq. 7
MUFTI_GAMMA = 4                         # gamma in Eq. 8
MUFTI_K_CANDIDATES = (3, 5, 8, 10, 15)  # the paper does not give k, so it is tuned by CV
IDW_EPS = 0.1
IDW_POWER = 4

# shocks
SHOCK_GAMMA = 0.1                       # Eq. 11 / 13 threshold
SHOCK_MIN_JUMP = 0.1                    # a case "has a shock" only if the Cp jump exceeds this
SHOCK_BAND = 0.05                       # half-width (x/c) of the shock region used by the shock-region error

# convergence status that is dropped in the "clean" runs
DROP_STATUS = ("flagged",)

# autoencoder route (latent size kept equal to ISOMAP for a fair comparison)
AE_DIM = ISO_DIM
AE_WIDTHS = (512, 256, 64)
AE_EPOCHS = int(os.environ.get("RAE_AE_EPOCHS", 3000))
AE_LR = 1e-3

# fixed train/test split used by every multi-set experiment
TEST_FRACTION = 0.2
SPLIT_FILE = DATA / "splits.json"
