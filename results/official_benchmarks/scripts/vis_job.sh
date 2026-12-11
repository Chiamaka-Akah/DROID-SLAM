#!/bin/bash
# einstein_1: official ETH3D run without and with --upsample, check the poses match,
# then render the dense reconstruction headless.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate droidslam
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1} DROID_SEED=0
B=~/droidslam_demos; R=$B/DROID-SLAM; SEQ=${SEQ:-einstein_1}
D=${DATA:-$HOME/benchmark/data/raw/eth3d_slam/$SEQ}; V=$B/results/vis/$SEQ
mkdir -p "$V"; cd "$R" || exit 1
echo "VIS_START $(date +%T) seq=$SEQ data=$D"
for mode in noup up; do
  extra=""; [ $mode = up ] && extra="--upsample"
  t0=$(date +%s)
  DROID_TRAJ_OUT=$V/$mode.traj.npy DROID_RECON_OUT=$V/$mode.recon.pt timeout 20m \
    python "$B/run_official.py" evaluation_scripts/test_eth3d.py --datapath="$D" --weights=droid.pth --disable_vis $extra > "$V/$mode.log" 2>&1
  echo "$mode rc=$? wall=$(( $(date +%s) - t0 ))s rmse=$(grep -E '^\s*rmse' "$V/$mode.log" | awk '{print $2}')"
done
python - "$V" <<'PY'
import sys, numpy as np
V = sys.argv[1]
a, b = np.load(f"{V}/noup.traj.npy"), np.load(f"{V}/up.traj.npy")
print("POSE_CHECK shapes", a.shape, b.shape, "identical", a.shape == b.shape and np.array_equal(a, b),
      "max_abs_diff", float(np.abs(a - b).max()) if a.shape == b.shape else "shape mismatch")
PY
python "$B/vis_recon.py" --recon "$V/up.recon.pt" --traj "$V/up.traj.npy" --data "$D" --out "$V"
echo "VIS_DONE $(date +%T)"
