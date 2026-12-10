# Verification and validation of the CFD

| | question | evidence | where |
|---|---|---|---|
| **Code verification** | does SU2 solve RANS-SA correctly? | SU2's SA model is verified against the NASA Turbulence Modeling Resource cases (cite SU2 papers / TMR) | literature |
| **Iterative convergence** | is each solution converged? | rms[Rho] drop, CL/CD Cauchy < 1e-6 over 200 iterations, CL drift < 0.5 % | every case, `all_cases_summary.csv`, convergence figure |
| **Wall resolution** | is the boundary layer resolved? | y+ < 1 on every case | `yplus` figure |
| **Grid convergence** | how much do results change with the mesh? | 3 similar grids (refinement 1.5), observed order, Richardson extrapolation, GCI of the production grid | this folder |
| **Domain size** | is the far field far enough? | production grid with the far field at 50 c and 100 c | this folder |
| **Mesh study** | why the original mesh was replaced | original vs fine mesh, 4 cases | `../mesh_study` |
| **Validation** | is the physics right? | Case 9 (M 0.729, AoA 2.31, Re 6.5e6): surface Cp vs experiment, CL and CD | `../experiment`, `validation_case9` figure |

## Grids (`meshes/`)
| grid | cells | surface nodes | first cell |
|---|---|---|---|
| L1 coarse | 26,540 | 301 | 3.0e-6 c |
| L2 medium = production | 58,901 | 451 | 2.0e-6 c |
| L3 fine | 131,144 | 676 | 1.3e-6 c |
| L2_R100 | 63,147 | 451 | 2.0e-6 c, far field 100 c |

All lengths scale by the same factor; built with `tools/make_grid_family.py`. Cells grow by about 2.2x per level,
so the refinement ratio is about 1.5.

## Cases (`cases.csv`)
Case 9 (validation), 0154 (subsonic, high lift), 1065 (transonic, two shocks), 1045 (supersonic):
3 grids each, plus the 100 c far field for Case 9 and 1065. 14 runs, about 1-2 h on one node.

## Run (on Praganak, in this folder)
```
qsub job_vv.pbs
```
Results in `results/`: `gci.csv` (CL, CD, CMz, shock position: values on L1-L3, observed order p,
extrapolated value, GCI of the production grid), `farfield.csv`, `grid_convergence.png`, `cp_grids_<case>.png`.
`experiments/build_publication.py` turns them into the paper tables `grid_convergence` and `farfield`.

## Limits to state in the paper
- Experimental data exist only near Mach 0.73. For Mach 0.8-1.2 the evidence is verification (grid and domain), not validation.
- SA places the Case 9 shock slightly upstream of the experiment (about 0.53 c vs 0.55 c), a known model trait.
- Reference: Celik et al. (2008), J. Fluids Eng. 130(7), 078001.
