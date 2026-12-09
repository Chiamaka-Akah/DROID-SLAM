#!/bin/bash
# T-025 (copy of scripts/T-024_job.sh; only T, condition name and script paths changed): one run of the official
# demo.py flow (monocular, demo defaults) on the full NUFR-M3F ISEC 1st_floor cam1 extraction (5 bags),
# with commit-memory logging (record only) before and during the run.
cd /d/Robotics/DroidSLAM; T=T-025; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
# keep temp files of the run on D: (environment only, no algorithm change), as in T-022
mkdir -p logs/T-025_tmp
export TMP='D:\Robotics\DroidSLAM\logs\T-025_tmp' TEMP='D:\Robotics\DroidSLAM\logs\T-025_tmp'
echo start=$(date +%s) > $P; n=0; total=1; rc=0
STOPF=results/$T/commit_sampler.stop
for c in isec_1st_floor_cam1; do
  [ -f logs/$T.stop ] && break
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
  rm -f $STOPF
  $PY -I scripts/T-025_commit_mem.py before
  $PY -I scripts/T-025_commit_mem.py sample "D:\Robotics\DroidSLAM\results\T-025\commit_sampler.stop" &
  spid=$!
  $PY scripts/T-025_run_demo_nufr.py $c || rc=$?
  touch $STOPF; wait $spid
  n=$((n+1)); echo done=$n total=$total >> $P
done
echo finished=1 exit=$rc >> $P
