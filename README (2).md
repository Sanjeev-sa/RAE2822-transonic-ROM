# Data for: Accuracy versus physical bounds in reduced-order models of viscous transonic airfoil flow

S. Kumar, A. Tewari and A. Sinha, Indian Institute of Technology Bombay. Submitted to *Physics of Fluids* (2026).

DOI: https://doi.org/10.5281/zenodo.25046979

Code: https://github.com/Sanjeev-sa/RAE2822-transonic-ROM (a snapshot is included in this record as `code_v1.0.zip`)

## Files in this record

| File | Contents |
|---|---|
| `data_surface.zip` | The 1097 RANS solutions: case parameters (`cases.csv`), surface pressure and skin-friction magnitude at every node (`surface.npz`, `cp_surface_all.csv`, `cf_surface_all.csv`), integrated loads (`all_cases_summary.csv`) and convergence histories (`history.npz`) |
| `su2_setup.zip` | Meshes (production, coarse-wall, grid family and far-field study), SU2 8.3.0 configuration template, case lists, one example case and the AGARD Case 6 experimental data |
| `rom_results.zip` | Predictions, per-case errors and summaries of the reduced-order models |
| `field_results.zip` | Full-field reduced-order model outputs and training histories |
| `code_v1.0.zip` | Code: case generation, SU2 runs and post-processing, the reduced-order models, all experiments and figure scripts (snapshot of the GitHub repository) |

## Flow conditions

Steady RANS, Spalart-Allmaras model, SU2 8.3.0. Mach number 0.60 to 1.20, angle of attack 0 to 5 degrees, Reynolds number 3 to 8 million.

## Notes

- The skin friction is stored as a magnitude, |Cf|; its sign is not stored.
- `cases.csv` also lists the RAE2822 Case 6 validation run (id 9001).

## Licence

CC BY 4.0. Please cite the paper and this record.

## Contact

Sanjeev Kumar, shahsanjeev348@gmail.com
