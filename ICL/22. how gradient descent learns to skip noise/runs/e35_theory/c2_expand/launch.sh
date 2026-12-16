#!/bin/bash
# c2_expand simulation grid: 3 alpha x 4 T, ~2e7 sequence-steps per run, 6 at a time, 4 threads each
cd "$(dirname "$0")/../../../experiments"
export TMPDIR=~/.cache/ashu_tmp NT=4
L=../runs/e35_theory/c2_expand/logs
run() { nice -n 10 python3 e35_c2_expand_sim.py $1 $2 $3 7 $4 > $L/a$1_T$2.log 2>&1; }
( run 1.0 10000 2000 1000; run 1.0 300 60000 20000 ) &
( run 0.6 10000 2000 1000; run 0.6 300 60000 20000 ) &
( run 0.2 10000 2000 1000; run 0.2 300 60000 20000 ) &
( run 1.0 3000 6000 3000;  run 1.0 1000 20000 10000 ) &
( run 0.6 3000 6000 3000;  run 0.6 1000 20000 10000 ) &
( run 0.2 3000 6000 3000;  run 0.2 1000 20000 10000 ) &
wait
