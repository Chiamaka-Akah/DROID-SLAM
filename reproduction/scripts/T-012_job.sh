#!/usr/bin/env bash
# T-012: one wrapper run of the official demo.py flow on TUM fr3_long_office_household (own fresh process).
cd /d/Robotics/DroidSLAM; T=T-012; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
SEQ=rgbd_dataset_freiburg3_long_office_household
echo start=$(date +%s) > $P; n=0; total=1; rc=0
for r in 0; do
  [ -f logs/$T.stop ] && break
  $PY scripts/T-012_run_demo_traj.py $SEQ || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
