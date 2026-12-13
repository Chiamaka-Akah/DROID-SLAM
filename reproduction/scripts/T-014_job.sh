cd /d/Robotics/DroidSLAM; T=T-014; P=logs/$T.progress; PY=/d/Softeware/miniconda/envs/droid/python.exe
export CUDA_VISIBLE_DEVICES=0
echo start=$(date +%s) > $P; n=0; total=1; rc=0
if [ ! -f logs/$T.stop ]; then
  $PY scripts/T-014_render_video.py || rc=$?
  n=$((n+1)); echo done=$n total=$total >> $P
fi
echo finished=1 exit=$rc >> $P
