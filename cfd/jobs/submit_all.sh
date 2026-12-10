#!/bin/bash
# Split the unfinished cases into NJOBS lists and submit one PBS job per list.
# Usage (from cfd/jobs):  bash submit_all.sh            -> 4 jobs on himem
#                         NJOBS=8 QUEUE=medium bash submit_all.sh
NJOBS=${NJOBS:-4}
QUEUE=${QUEUE:-himem}
SU2_BIN=${SU2_BIN:-$HOME/su2/bin}
cd "$(dirname "$0")/.."
python3 tools/make_cases.py > /dev/null
ls -d runs/case_*/ | sed 's#/$##' | while read d; do
  grep -q "Exit Success" "$d/su2.log" 2>/dev/null || echo "$d"
done > jobs/todo.txt
echo "$(wc -l < jobs/todo.txt) cases to run, $NJOBS jobs on $QUEUE"
rm -f jobs/list_*.txt
split -n r/$NJOBS -d jobs/todo.txt jobs/list_
cd jobs
for f in list_*; do
  qsub -q "$QUEUE" -v LIST="jobs/$f",SU2_BIN="$SU2_BIN" job_chunk.pbs
done
