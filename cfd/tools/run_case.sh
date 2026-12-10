#!/bin/bash
# Run one case folder; skip it if it already finished. Usage: run_case.sh runs/case_0154
# Writes wall_time.txt (seconds, 1 core) for the cost comparison in the paper.
d=$1
cd "$d" || exit 1
grep -q "Exit Success" su2.log 2>/dev/null && exit 0
t0=$(date +%s)
SU2_CFD case.cfg > su2.log 2>&1
echo $(( $(date +%s) - t0 )) > wall_time.txt
grep -q "Exit Success" su2.log && echo ok > done.txt || echo failed > done.txt
