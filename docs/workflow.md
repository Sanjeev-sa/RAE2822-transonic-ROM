# rae_rom

Non-intrusive reduced-order models for RANS (SA) surface flow on the RAE2822 airfoil, Mach 0.6-1.2.
Inputs: Mach, angle of attack, Reynolds number. Outputs: surface Cp and |Cf| at 451 nodes, and CL, CD, CM.

```
(Mach, AoA, Re) --MLP--> latent z --map back--> [Cp | Cf]
```

Three ways to build the latent space and map it back:

| route | latent space | back to the field |
|---|---|---|
| ISOMAP (main) | ISOMAP, 902 -> 10 | back-map over neighbour snapshots (ours: KNN, IDW, KRR, Convex; Mufti Eq. 6-8) |
| Autoencoder | encoder, 902 -> 10 | learned decoder |
| POD (baseline) | 15 POD modes | linear (also POD + Kriging) |

Plus a direct MLP (inputs -> 902 values) as a reference.

Two families are compared: **data-driven / ML** (ISOMAP + MLP + back-maps, autoencoder, POD + MLP, direct MLP) and
**physics / mathematics based, no neural network in the reconstruction** (POD + Kriging, local POD by regime,
ISOMAP-Local LLE, and PC-ROM). Every route can be used plain, shock-registered,
or Prandtl-Glauert scaled.

## Version 2 workflow (fine mesh, converged CFD) - start here

The original CFD (v1) used a wall spacing of y+ ~ 30 and 1000 iterations. The mesh study in
`cfd/mesh_study/` showed Cp changes by 10-29 % and Cf by ~90 % on a y+ < 1 mesh, and Case 9
loses its shock on the old mesh. All 1097 cases are therefore re-run (v2).

| step | where | command |
|---|---|---|
| 1. CFD, 1097 cases + Case 9 | Praganak, `cfd/jobs` | `bash submit_all.sh` (rerun it until `python3 ../tools/status.py` shows all finished) |
| 2. gather CFD | Praganak, `cfd` | `~/miniconda3/bin/python tools/collect.py` -> `data/v2/` |
| 3. all ROM experiments | Praganak, `hpc` | `bash run_all_v2.sh`, then `bash run_all_v2.sh final` |
| 4. zip results | Praganak, `hpc` | `bash collect_results.sh` -> `rae_rom_results_v2.zip` |

`RAE_DATA=v2` is the default (results in `results_v2/`, logs in `logs_v2/`); `RAE_DATA=v1` reproduces the
original study (results in `results/`). Step 3 ends with `experiments/build_publication.py`, which writes
every paper table (CSV + LaTeX) and figure (PNG + PDF) to `publication/`:

| output | content |
|---|---|
| `tables/cfd_setup`, `dataset`, `mesh_study`, `validation_case9` | CFD set-up, data set, mesh study, Case 9 forces |
| `tables/accuracy`, `accuracy_by_mach`, `input_selection_cv` | ROM accuracy over 3 seeds, per Mach band, input-selection CV |
| `figures/dataset_coverage`, `convergence`, `yplus` | data set and CFD quality |
| `figures/mesh_study`, `validation_case9` | old vs fine mesh; Case 9 vs experiment (put `cp.exp.gen` in `cfd/experiment/`) |
| `figures/accuracy_methods`, `cp_cf_examples`, `error_vs_mach` | ROM results |

## Data (`data/`)

| set | cases | Mach | Re | AoA | files |
|---|---|---|---|---|---|
| base train | 400 | 0.6-0.8 | 3-8e6 | 0-5 | `base/cp_surface.csv`, `cf_surface.csv`, `inputs_400.csv` |
| base test | 100 | 0.6-0.8 | 3-8e6 | 0-5 | `base/*_test.csv`, `parameters_100cases.csv` |
| sup297 | 297 | 0.8-1.2 | 6.756e6 fixed | 0-5 | `sup297/vtu/`, `inputs.csv`, `convergence.csv` |
| tra300 | 300 | 0.75-1.2 | 3-8e6 | 0-5 | `tra300/vtu/`, `inputs.csv`, `status.csv` |

All four sets use the same surface mesh (451 nodes, same order), so they can be pooled directly.
Status labels: `tra300` clean 225 / mild_drift 57 / flagged 18 (strong force drift, Mach 0.75-0.79);
`sup297` clean 195 / unconverged 102 (missed the residual target, all at Mach 0.80-0.95).
`splits.json` holds the fixed test cases: base500 = the original 100 held-out cases (ids 401-500), sup297 and tra300 = a random 20 %.

## Package (`rae_rom/`)

| file | content |
|---|---|
| `config.py` | every setting |
| `data.py` | loaders, surface topology, pooled train/test split |
| `vtu.py` | SU2 surface `.vtu` reader |
| `embed.py` | stacked [Cp, Cf] snapshot, ISOMAP, POD |
| `autoencoder.py` | autoencoder latent space (torch; scikit-learn fallback) |
| `regress.py` | 5x500 MLP (torch, GPU if present; scikit-learn fallback), Kriging |
| `backmap.py` | **our back-maps**: KNN, IDW, kernel ridge, Convex (non-negative weights) |
| `backmap_mufti.py` | **Mufti et al. back-map**, Eq. 6-8, as published |
| `metrics.py` | **our error measures**: per-case relative L2, gradient-weighted error, shock detection rate, location (% chord), jump, shock-window error |
| `metrics_mufti.py` | **Mufti et al. error measures**, Eq. 9-14, as published |
| `forces.py` | CL, CD, CM from Cp and Cf (CL matches SU2 exactly, CD within 0.32 %) |
| `shock.py` | shock detection (ours, and the literal Eq. 11/13) |
| `physics.py` | stagnation / vacuum / Rankine-Hugoniot relations, constraint layer, physics-consistency check |
| `baselines.py` | non-ML literature baselines: local POD by regime, ISOMAP-Local LLE |
| `register.py` | shock registration of the upper surface |
| `pipeline.py` | fit all routes, score, write `results/<experiment>/` |

## Experiments (`experiments/`)

| script | question |
|---|---|
| `e14_revaried_main.py` | **main**: Re-varied pool (base500 + tra300, train 640 / test 160): global, registered, Prandtl-Glauert, + fixed-Re data, subsonic / supersonic models |
| `e13_revaried_learning_curve.py` | learning curve 50 -> 640 on the Re-varied pool, per Mach band |
| `e01_baseline.py` | 400 train -> 100 test, ISOMAP back-maps vs POD |
| `e10_autoencoder.py` | ISOMAP vs autoencoder vs POD vs direct MLP; plain / shock-registered / Prandtl-Glauert scaled |
| `e06_extended.py` | one model for Mach 0.6-1.2 (pooled 1097 cases); with / without flagged and unconverged cases |
| `e09_regimes.py` | separate subsonic (M < 1) and supersonic (M >= 1) models; cross-regime extrapolation |
| `e12_reynolds_transfer.py` | can fixed-Re data stand in for Re-varied data above Mach 0.8? |
| `e08_prandtl_glauert.py` | raw inputs vs beta input vs beta*Cp target |
| `e02_no_reynolds.py` | does the model need Re? |
| `e03_extrapolation.py` | train below / test above a Mach, Re or AoA limit |
| `e04_tuning.py` | ISOMAP dimension and neighbours (training CV only) |
| `e05_learning_curve.py` | error against number of training cases |
| `e15_pc_rom.py` | **PC-ROM**, the physics-constrained ROM: similarity scaling + shock registration + constraint layer, on POD and ISOMAP |
| `e16_nonml_baselines.py` | non-ML baselines from the literature: local POD by regime (Dupuis et al.), ISOMAP-Local LLE (Li & Song 2024) |
| `e17_forces_physics.py` | direct force models (inputs -> CL, CD, CM) and physics consistency of all saved predictions (run last) |
| `make_figures.py` | figures from `results/` |

Each experiment writes `summary.csv` (one row per method and test set), `per_case.csv` (one row per case),
`pred_*.npz` (predicted fields) and `model_info.json` into `results/<experiment>/`.

## Run

```
pip install numpy scipy pandas scikit-learn torch matplotlib
./run_queue.sh            # all experiments; skips the ones already marked done in logs/
python experiments/e01_baseline.py   # or one at a time
```
On the PBS cluster (8 parallel jobs, then E17 and figures automatically):
```
cd hpc && nano job_exp.pbs       # set the queue name (and module load line if needed)
bash submit_all.sh
qstat -u $USER                   # watch the jobs;  tail -f ../logs/<experiment>.log  for progress
bash collect_results.sh          # at the end: rae_rom_results.zip with every table and figure
```

Settings can be shortened for a quick test: `RAE_EPOCHS=50 RAE_AE_EPOCHS=50 python experiments/e01_baseline.py`.
Without torch the networks fall back to scikit-learn (same architecture, no cosine schedule); report torch numbers.
