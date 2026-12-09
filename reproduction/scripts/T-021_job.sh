#!/usr/bin/env bash
# T-021: link / download the NUFR-M3F ISEC 1st_floor Drive folder + ISEC cams_calib.yaml (no GPU), then verify.
cd /d/Robotics/DroidSLAM; T=T-021; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""
echo start=$(date +%s) > $P; rc=0
# listing.json was produced by the 'list' stage before this job; fetch writes done=N total=M per file and honours logs/$T.stop
$PY scripts/T-021_download.py fetch || rc=$?
$PY scripts/T-021_download.py verify || rc2=$?
[ "$rc" = 0 ] && rc=${rc2:-0}
echo finished=1 exit=$rc >> $P
