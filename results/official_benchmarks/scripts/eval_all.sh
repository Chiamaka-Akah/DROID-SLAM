#!/bin/bash
# Official DROID-SLAM evaluations, one sequence per process, sequential on one GPU.
# Waits for the download markers written by dl_main.sh / dl_tartan.sh.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate droidslam
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} DROID_SEED=0
B=~/droidslam_demos; R=$B/DROID-SLAM; O=$B/results; M=$B/markers
mkdir -p "$O" "$M"; cd "$R" || exit 1
echo "EVAL_START $(date +%T) gpu=$CUDA_VISIBLE_DEVICES"

run() {  # run <dataset> <seq> <timeout_min> <script> [args...]
  local ds=$1 seq=$2 tmo=$3; shift 3
  local d=$O/$ds; mkdir -p "$d"
  [ -f "$d/$seq.rc" ] && { echo "skip $ds/$seq (already done)"; return; }
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$CUDA_VISIBLE_DEVICES" -lms 1000 > "$d/$seq.mem" 2>/dev/null &
  local sp=$! t0; t0=$(date +%s)
  DROID_TRAJ_OUT=$d/$seq.traj.npy timeout "${tmo}m" python "$B/run_official.py" "$@" > "$d/$seq.log" 2>&1
  local rc=$?
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  local peak; peak=$(sort -n "$d/$seq.mem" | tail -1)
  echo $rc > "$d/$seq.rc"
  echo "$(date +%T) $ds $seq rc=$rc wall=$(( $(date +%s) - t0 ))s peakMB=${peak:-NA}" | tee -a "$O/runs.txt"
}
nodata() { echo "$(date +%T) $1 $2 rc=nodata wall=0s peakMB=NA" | tee -a "$O/runs.txt"; }
waitfor() { until [ -f "$M/$1_READY" ] || [ -f "$M/$1_FAILED" ]; do sleep 60; done; [ -f "$M/$1_READY" ]; }
summ() { python "$B/summarize.py" "$O" > "$O/summary_stdout.txt" 2>&1; }

# 1) TUM-RGBD fr1, monocular (tools/evaluate_tum.sh)
for s in 360 desk desk2 floor plant room rpy teddy xyz; do
  q=rgbd_dataset_freiburg1_$s
  if [ -d "datasets/TUM-RGBD/$q/rgb" ]; then
    run tum "$q" 30 evaluation_scripts/test_tum.py --datapath="datasets/TUM-RGBD/$q" --weights=droid.pth --disable_vis
  else nodata tum "$q"; fi
done
summ; touch "$M/EVAL_TUM_DONE"; echo "TUM_DONE $(date +%T)"

# 2) EuRoC, stereo only (tools/evaluate_euroc.sh --stereo)
if waitfor EUROC; then
  for q in MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult; do
    if [ -d "datasets/EuRoC/$q/mav0/cam1/data" ]; then
      run euroc_stereo "$q" 45 evaluation_scripts/test_euroc.py --datapath="datasets/EuRoC/$q" --gt="data/euroc_groundtruth/$q.txt" --disable_vis --weights=droid.pth --stereo
    else nodata euroc_stereo "$q"; fi
  done
else echo "EUROC download failed; EuRoC skipped"; fi
summ; touch "$M/EVAL_EUROC_DONE"; echo "EUROC_DONE $(date +%T)"

# 3) ETH3D-SLAM, RGB-D (tools/evaluate_eth3d.sh); the 6 dark scenes it comments out run separately
OFFICIAL=$(sed -n '/^evalset=(/,/^)/p' tools/evaluate_eth3d.sh | grep -v -E '^evalset|^\)' | grep -v '#' | tr -d ' ')
DARK=$(sed -n '/^evalset=(/,/^)/p' tools/evaluate_eth3d.sh | grep '#' | tr -d ' #')
if waitfor ETH3D; then
  for q in $OFFICIAL; do
    if [ -f "datasets/ETH3D-SLAM/$q/calibration.txt" ]; then
      run eth3d "$q" 30 evaluation_scripts/test_eth3d.py --datapath="datasets/ETH3D-SLAM/$q" --weights=droid.pth --disable_vis
    else nodata eth3d "$q"; fi
  done
  for q in $DARK; do
    if [ -f "datasets/ETH3D-SLAM/$q/calibration.txt" ]; then
      run eth3d_dark "$q" 30 evaluation_scripts/test_eth3d.py --datapath="datasets/ETH3D-SLAM/$q" --weights=droid.pth --disable_vis
    else nodata eth3d_dark "$q"; fi
  done
else echo "ETH3D download failed; ETH3D skipped"; fi
summ; touch "$M/EVAL_ETH3D_DONE"; echo "ETH3D_DONE $(date +%T)"

# 4) TartanAir test set, mono + stereo (README commands, one --scene per process)
scenes() {  # official scene list from test_tartanair.py, else the folder listing
  local l; l=$(python - "$1" <<'PY'
import re, sys
src = open("evaluation_scripts/test_tartanair.py").read()
m = re.search(r"^" + sys.argv[1] + r"\s*=\s*(.+)$", src, re.M)
try:
    print(" ".join(eval(m.group(1))))
except Exception:
    pass
PY
)
  [ -n "$l" ] && { echo "$l"; return; }
  ls "datasets/tartanair_test/$2"
}
if waitfor TARTAN; then
  for sc in $(scenes MONO_TEST_SCENES mono); do
    run tartan_mono "$sc" 40 evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/mono --gt_path datasets/tartanair_test/mono_gt --disable_vis --scene "$sc"
  done
  for sc in $(scenes STEREO_TEST_SCENES stereo); do
    run tartan_stereo "$sc" 40 evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/stereo --gt_path datasets/tartanair_test/stereo_gt --stereo --disable_vis --scene "$sc"
  done
else echo "TARTAN download failed; TartanAir skipped"; fi
summ; touch "$M/EVAL_TARTAN_DONE"
echo "EVAL_DONE $(date +%T)"
