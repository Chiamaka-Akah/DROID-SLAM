#!/bin/bash
# T-022: one run of the official demo.py flow (monocular, demo defaults) on NUFR-M3F ISEC 1st_floor cam1 (first half).
cd /d/Robotics/DroidSLAM; T=T-022; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
# C: has 0 bytes free on 2026-12-09: keep temp files of the run on D: (environment only, no algorithm change)
mkdir -p logs/T-022_tmp
export TMP='D:\Robotics\DroidSLAM\logs\T-022_tmp' TEMP='D:\Robotics\DroidSLAM\logs\T-022_tmp'
echo start=$(date +%s) > $P; n=0; total=1; rc=0
for c in isec_1st_floor_cam1_half; do
  [ -f logs/$T.stop ] && break
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
  $PY scripts/T-022_run_demo_nufr.py $c || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
