#!/bin/bash
# 5 alpha x 5 log-spaced T grid (same as e34), all three pulls per sequence
cd "$(dirname "$0")/../../experiments"
export TMPDIR=~/.cache/ashu_tmp NT=2
for a in 0.2 0.4 0.6 0.8 1.0; do
  for T in 100 562 3162; do nice -n 10 python3 e35_a2_c2_pull.py sim $a $T 10000 1 > ../runs/e35_pulls_sim/logs/a${a}_T${T}.log 2>&1 & done
  for s in 1 2; do nice -n 10 python3 e35_a2_c2_pull.py sim $a 17783 5000 $s > ../runs/e35_pulls_sim/logs/a${a}_T17783_s$s.log 2>&1 & done
  for s in 1 2 3 4 5; do nice -n 10 python3 e35_a2_c2_pull.py sim $a 100000 2000 $s > ../runs/e35_pulls_sim/logs/a${a}_T100000_s$s.log 2>&1 & done
done
wait
