#!/bin/bash
# E36 sim phase 2 (accumulates onto phase 1): traj to K=4000 (5.18M seqs), random to K=2000, tsweep large.
export TMPDIR=~/.cache/ashu_tmp
PY="nice -n 10 /home/hariguru/miniconda3/envs/ashu_env/bin/python experiments/e36_sim_grad.py run"
D=$1
if [ "$2" = lo ]; then AL="0.2 0.4 0.6"; RID=$(seq -f "random_%02g" 0 9); TA=0.6; else AL="0.8 1.0"; RID=$(seq -f "random_%02g" 10 19); TA=0.8; fi
until grep -q DONE runs/e36_field/sim/logs/run_$2.log; do sleep 10; done
TR=""; for a in $AL; do for s in 0 1 2 5 10 20 50 100 300 1000; do TR="$TR traj_a${a}_s${s}"; done; done
$PY traj 1800 $D $TR
$PY random 900 $D $RID
$PY traj 1800 $D $TR
$PY random 900 $D $RID
for T_K in 100:3600 200:1800 400:900 800:360 1600:180; do T=${T_K%%:*}; K=${T_K##*:}
  ID=""; for s in 20 100 1000; do ID="$ID tsweep_a${TA}_s${s}_T${T}"; done
  $PY tsweep $K $D $ID
done
echo DONE2
