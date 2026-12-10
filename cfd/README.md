# RAE2822 CFD data set, version 2 (fine mesh, converged)

All 1097 cases of the ROM data set plus the experimental validation case (Case 9), on a
mesh with y+ < 1 and run until lift and drag settle.

## Why version 2
The mesh study (`mesh_study/`) showed the original mesh (first cell 3.1e-4 c, y+ about 25-35)
gives the wrong boundary layer: Cf about 10x too low, and Case 9 without its shock
(CL 0.47 vs about 0.73 on the fine mesh). Cp changes by 10-29 %, Cf by about 90 %.

| | v1 (original) | v2 (this folder) |
|---|---|---|
| mesh | 45,143 points, first cell 3.1e-4 c | 44,341 points, first cell 2e-6 c, same 451 surface nodes |
| y+ | 25-35 | below 1 |
| stopping | 1000 iterations | CL and CD change < 1e-6 over 200 iterations (cap 10,000) |
| SU2 | 8.2.0 (laptop) | 8.3.0 (Praganak) |

## Folders
| path | content |
|---|---|
| `cases.csv` | 1097 ROM cases (ids 1-1100) + validation case 9001 (M 0.729, AoA 2.31, Re 6.5e6) |
| `template.cfg` | SU2 settings; `{mach} {aoa} {re} {mesh}` are filled per case |
| `mesh/` | fine and old meshes, Gmsh script that builds the fine mesh, surface node order |
| `tools/make_cases.py` | writes `runs/case_<id>/` with `case.cfg` and `mesh.su2` |
| `tools/run_case.sh` | runs one case, skips it if already finished |
| `tools/status.py` | finished / running / failed / not started |
| `tools/collect.py` | gathers all cases into `../data/v2/` for the ROM code |
| `jobs/` | PBS job and submit script (56 cases at a time per node) |
| `mesh_study/` | 4 cases on old and fine mesh, converged, and the comparison table |

## One folder per case (`runs/case_0154/` etc.)
| file | content |
|---|---|
| `case.cfg` | SU2 settings with this case's Mach, AoA, Re |
| `mesh.su2` | the fine mesh (link to `mesh/rae2822_fine.su2`; set `COPY_MESH=1` before the first submit for real copies, about 4 GB in total) |
| `su2.log` | solver output |
| `wall_time.txt` | run time in seconds on one core (for the cost comparison) |
| `history.csv` | SU2 history, every iteration |
| `restart_flow.dat` | converged solution (restart file) |
| `flow.vtu` | whole flow field for ParaView (Mach, pressure, ... contours) |
| `surface_flow.vtu` / `.csv` | surface solution from SU2 |
| `case_0154_M0.6720_AoA4.940_Re6.984e6_history.csv` | every iteration: all residuals, CL, CD, CSF, CMx/y/z, CFx/y/z, CEff (written by `collect.py`) |
| `case_0154_M0.6720_AoA4.940_Re6.984e6_surface.csv` | 451 surface nodes: x, y, Cp, p, Mach, T, y+, Cf_x, Cf_y, \|Cf\| (written by `collect.py`) |

`collect.py` also writes `../data/v2/all_cases_summary.csv`: one row per case with the inputs, the final
value of every history column, iterations, CL drift, y+, run time and status.
Also `cp_surface_all.csv` and `cf_surface_all.csv`: x/c, y/c and one column per case, the same layout as the v1 files.

## Run (on Praganak, inside this `cfd` folder)
```
cd jobs && bash submit_all.sh          # 4 jobs on himem, about 3 h each
python3 ../tools/status.py             # progress
bash submit_all.sh                     # again later: only unfinished cases are resubmitted
cd .. && ~/miniconda3/bin/python tools/collect.py
```
`collect.py` writes the named per-case CSVs, `../data/v2/all_cases_summary.csv`, and the ROM files `cases.csv`, `surface.npz`, `history.npz`.

## Status rule
clean = SU2 finished, stopped before the 10,000-iteration cap, rms[Rho] < -6, and CL changed
less than 0.5 % over the last 200 iterations. Everything else is `flagged` and is left out of
the "clean" ROM runs, as before.
