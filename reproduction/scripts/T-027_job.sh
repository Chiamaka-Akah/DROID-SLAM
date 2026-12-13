cd /d/Robotics/DroidSLAM; T=T-027; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=""
mkdir -p results/$T
echo start=$(date +%s) > $P; n=0; total=1; rc=0
if [ ! -f logs/$T.stop ]; then
  $PY -u scripts/T-027_lidar_ref.py > results/$T/run.log 2>&1 || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
fi
echo finished=1 exit=$rc >> $P
