#!/bin/bash
# After eval_all.sh has finished, rerun once every CRASHED run: rc != 0, i.e. the
# program exited with an error, was killed (137) or timed out (124). Runs that finished
# with rc=0 are never rerun, even if tracking failed. At most one retry per sequence.
# Same commands as eval_all.sh. Earlier files are kept as <seq>.attemptN.*; runs.txt
# keeps every attempt's line.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate droidslam
echo 1000 > /proc/self/oom_score_adj   # if RAM runs out, kill us, not other users
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} DROID_SEED=0
B=~/droidslam_demos; R=$B/DROID-SLAM; O=$B/results; M=$B/markers
cd "$R" || exit 1
echo "RETRY_WAIT $(date +%T)"
until [ -f "$M/EVAL_TARTAN_DONE" ] && ! pgrep -u "$USER" -f "^/bin/bash ./eval_all.sh" > /dev/null; do sleep 60; done
echo "PIPELINE_FINISHED $(date +%T)"

memok() { awk '/MemAvailable/{a=$2} /SwapFree/{s=$2} END{exit !((a+s)/1048576 >= 18)}' /proc/meminfo; }
waitmem() {
  for i in $(seq 1 60); do memok && return; echo "waiting for RAM+swap >= 18 GB $(date +%T)"; sleep 60; done
  echo "memory wait timed out, running anyway $(date +%T)"
}
cmd_for() {  # identical to eval_all.sh
  case $1 in
    tum) echo "evaluation_scripts/test_tum.py --datapath=datasets/TUM-RGBD/$2 --weights=droid.pth --disable_vis" ;;
    euroc_stereo) echo "evaluation_scripts/test_euroc.py --datapath=datasets/EuRoC/$2 --gt=data/euroc_groundtruth/$2.txt --disable_vis --weights=droid.pth --stereo" ;;
    eth3d|eth3d_dark) echo "evaluation_scripts/test_eth3d.py --datapath=datasets/ETH3D-SLAM/$2 --weights=droid.pth --disable_vis" ;;
    tartan_mono) echo "evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/mono --gt_path datasets/tartanair_test/mono_gt --disable_vis --scene $2" ;;
    tartan_stereo) echo "evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/stereo --gt_path datasets/tartanair_test/stereo_gt --stereo --disable_vis --scene $2" ;;
  esac
}
tmo_for() { case $1 in euroc_stereo) echo 45 ;; tartan_*) echo 40 ;; *) echo 30 ;; esac; }

# select: last attempt crashed (rc != 0; rc=nodata means missing input data, not a crash)
# and the sequence has had only one attempt so far
awk '{k=$2" "$3; rc[k]=$4; n[k]++} END{for (k in rc) if (rc[k]!="rc=0" && rc[k]!="rc=nodata" && n[k]==1) print k}' \
  "$O/runs.txt" | sort > "$M/retry_list.txt"
echo "RETRY_LIST: $(tr '\n' ';' < "$M/retry_list.txt")"
while read -r ds seq; do
  [ -z "$ds" ] && continue
  d=$O/$ds
  n=1; while [ -e "$d/$seq.attempt$n.log" ]; do n=$((n+1)); done
  for ext in log rc mem traj.npy; do [ -e "$d/$seq.$ext" ] && mv "$d/$seq.$ext" "$d/$seq.attempt$n.$ext"; done
  waitmem
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 1000 > "$d/$seq.mem" 2>/dev/null &
  sp=$!; t0=$(date +%s)
  # shellcheck disable=SC2046
  DROID_TRAJ_OUT=$d/$seq.traj.npy timeout "$(tmo_for "$ds")m" python "$B/run_official.py" $(cmd_for "$ds" "$seq") > "$d/$seq.log" 2>&1
  rc=$?
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  peak=$(sort -n "$d/$seq.mem" | tail -1)
  echo $rc > "$d/$seq.rc"
  echo "$(date +%T) $ds $seq rc=$rc wall=$(( $(date +%s) - t0 ))s peakMB=${peak:-NA} retry=1" | tee -a "$O/runs.txt"
done < "$M/retry_list.txt"
python "$B/summarize.py" "$O" > "$O/summary_stdout.txt" 2>&1
touch "$M/RETRY_DONE"
echo "RETRY_DONE $(date +%T)"
