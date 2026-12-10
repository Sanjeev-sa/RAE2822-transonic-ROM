# Reduced-order models of viscous transonic flow over the RAE2822 airfoil

Code for the paper:

> S. Kumar, A. Tewari and A. Sinha, "Accuracy versus physical bounds in reduced-order models of viscous transonic airfoil flow," submitted to *Physics of Fluids* (2026).

Data (1097 RANS solutions, meshes, SU2 set-up and model outputs): https://doi.org/10.5281/zenodo.25046979

## Layout

| Folder / file | Contents |
|---|---|
| `rae_rom/` | Model package: data loading, ISOMAP and POD latent spaces, autoencoder, regression, back-maps (`backmap.py`, convex and affine), loads, shock detection, metrics |
| `rae_rom/paper/` | Figure scripts for the paper |
| `experiments/` | One script per study (`e01_baseline.py` to `e27_envelope.py`), `make_figures.py`, `build_publication.py` |
| `cfd/` | SU2 configuration template, case lists (`cases.csv`, `sweeps.csv`), case generation, runs and post-processing (`tools/`), cluster jobs (`jobs/`) |
| `cfd/vv/` | Grid and domain study (grid family, runs, GCI) |
| `Mesh_Verification/mesh_study/` | Coarse-wall versus fine-wall mesh study |
| `hpc/`, `jobs/` | PBS scripts used to run the experiments on the cluster |
| `cf_case6.py`, `cf_mesh_check.py`, `cf_sign_check.py`, `forces_vs_su2.py`, `shock_common_check.py`, `fig19_square.py` | Checks reported in the paper and supplementary material |
| `colab_run.ipynb` | Runs the main study on Google Colab |
| `docs/workflow.md` | Full workflow notes |

## Setup

```bash
git clone https://github.com/Sanjeev-sa/RAE2822_Data_Set_for-transonic.git
cd RAE2822_Data_Set_for-transonic
pip install -r requirements.txt
```

Download `data_surface.zip` from the Zenodo record and unzip it in the repository root. It creates `data/v2/`, which the code reads by default.

## Reproducing the results

```bash
cd experiments
python e01_baseline.py          # one study; results go to results_v2/
python build_publication.py     # all tables and figures
```

The CFD database is regenerated with SU2 8.3.0 from `cfd/` (see `cfd/README.md`); set `SU2_BIN` to the folder that holds `SU2_CFD`.

## Licence

Code: MIT (see `LICENSE`). Data on Zenodo: CC BY 4.0.

## Citation

Please cite the paper and the Zenodo record (see `CITATION.cff`).

## Contact

Sanjeev Kumar, shahsanjeev348@gmail.com
