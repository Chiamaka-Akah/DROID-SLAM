#!/bin/bash
# T-015: one probe-L1 run of the T-012 demo flow on TUM fr3_long_office_household.
cd /d/Robotics/DroidSLAM; T=T-015; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
echo start=$(date +%s) > $P; n=0; total=1; rc=0
for seq in rgbd_dataset_freiburg3_long_office_household; do
  [ -f logs/$T.stop ] && break
  $PY scripts/T-015_run_demo_probe.py $seq || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
