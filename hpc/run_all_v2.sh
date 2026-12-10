#!/bin/bash
# Step 1: four nodes run every experiment on the v2 data (fits the 4-job himem limit).
# Step 2 (after all four finish):  bash run_all_v2.sh final
cd "$(dirname "$0")"
Q=${QUEUE:-himem}
if [ "$1" == "final" ]; then
    qsub -q "$Q" -N rom_final -v SLOTS="e17_forces_physics+make_figures+build_publication" job_group.pbs
    exit
fi
qsub -q "$Q" -N rom_A -v SLOTS="e14_revaried_main|e10_autoencoder|e13_revaried_learning_curve" job_group.pbs
qsub -q "$Q" -N rom_B -v SLOTS="e19_split_inputs@0|e19_split_inputs@1|e19_split_inputs@2" job_group.pbs
qsub -q "$Q" -N rom_C -v SLOTS="e18_seed_check@1|e18_seed_check@2|e20_input_selection_cv|e15_pc_rom+e16_nonml_baselines" job_group.pbs
qsub -q "$Q" -N rom_D -v SLOTS="e06_extended|e05_learning_curve|e01_baseline+e09_regimes+e12_reynolds_transfer|e08_prandtl_glauert+e02_no_reynolds+e03_extrapolation+e04_tuning" job_group.pbs
