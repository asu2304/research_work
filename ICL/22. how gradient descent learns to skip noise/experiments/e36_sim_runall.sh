#!/bin/bash
# E36 sim driver: $1 = device, $2 = "lo" (alpha 0.2,0.4,0.6 / random 00-09 / tsweep a0.6) or "hi"
export TMPDIR=~/.cache/ashu_tmp
PY="nice -n 10 /home/hariguru/miniconda3/envs/ashu_env/bin/python experiments/e36_sim_grad.py run"
D=$1
if [ "$2" = lo ]; then AL="0.2 0.4 0.6"; RID=$(seq -f "random_%02g" 0 9); TA=0.6; else AL="0.8 1.0"; RID=$(seq -f "random_%02g" 10 19); TA=0.8; fi
TR=""; for a in $AL; do for s in 0 1 2 5 10 20 50 100 300 1000; do TR="$TR traj_a${a}_s${s}"; done; done
$PY traj 100 $D $TR
$PY random 100 $D $RID
for T_K in 100:400 200:200 400:100 800:40 1600:20; do T=${T_K%%:*}; K=${T_K##*:}
  ID=""; for s in 20 100 1000; do ID="$ID tsweep_a${TA}_s${s}_T${T}"; done
  $PY tsweep $K $D $ID
done
$PY traj 300 $D $TR
$PY random 100 $D $RID
echo DONE
