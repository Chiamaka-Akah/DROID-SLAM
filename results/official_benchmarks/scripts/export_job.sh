#!/bin/bash
# Build comparison tables, spike figures and the download package (CPU only).
set -u
B=$HOME/droidslam_demos; R=$B/DROID-SLAM; P=$HOME/miniforge3/envs/droidslam/bin/python
NAME=droidslam_eval_20261210
W=$B/export_work/$NAME
rm -rf $W; mkdir -p $W/tables $W/spikes $W/runs $W/config $W/scripts $W/recon_einstein_1 $B/export $B/logs $B/markers
cd $B
echo "start $(date +%T)"
$P scripts_export/error_spikes.py $R $B/results $W/spikes 12 > $B/logs/export_spikes.log 2>&1 || echo "SPIKES_FAIL rc=$?"
$P scripts_export/paper_compare.py $B/results $W/tables > $B/logs/export_compare.log 2>&1 || echo "COMPARE_FAIL rc=$?"
$P scripts_export/summary_figs.py $W >> $B/logs/export_compare.log 2>&1 || echo "FIGS_FAIL rc=$?"
echo "analysis done $(date +%T)"
# raw run outputs (official logs, return codes, GPU memory samples, trajectories; crashed attempt kept)
for ds in tum euroc_stereo eth3d eth3d_dark tartan_mono tartan_stereo; do
  mkdir -p $W/runs/$ds
  cp results/$ds/*.log results/$ds/*.rc results/$ds/*.mem results/$ds/*.npy $W/runs/$ds/ 2>/dev/null
done
cp results/summary.csv results/summary.md results/fail_table.csv results/failures.md results/runs.txt $W/runs/
# 3D reconstruction of ETH3D einstein_1 (the large *.recon.pt stays on liyun)
V=results/vis/einstein_1
cp $V/points.ply $V/traj.ply $V/render_*.png $V/traj.png $V/vis_stats.json $V/*.log $W/recon_einstein_1/ 2>/dev/null
# config and environment
git -C $R rev-parse HEAD > $W/config/droid_slam_commit.txt
git -C $R status --short > $W/config/droid_slam_git_status.txt
grep -n "add_argument" $R/evaluation_scripts/test_tum.py $R/evaluation_scripts/test_euroc.py \
  $R/evaluation_scripts/test_eth3d.py $R/evaluation_scripts/test_tartanair.py > $W/config/official_script_args.txt
$P -m pip freeze > $W/config/pip_freeze_droidslam_env.txt 2>/dev/null
{ $P --version; $P -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)";
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv;
  $HOME/miniforge3/envs/droidslam/bin/nvcc --version 2>/dev/null | tail -2; uname -a; } > $W/config/environment.txt 2>&1
sha256sum $R/droid.pth > $W/config/weights_sha256.txt 2>/dev/null
cp $B/run_official.py $B/eval_all.sh $B/summarize.py $B/fail_stats.py $B/retry_crashed.sh $B/vis_job.sh \
   $B/vis_recon.py $B/dl_main.sh $B/dl_tartan.sh $B/scripts_export/*.py $B/scripts_export/export_job.sh $W/scripts/ 2>/dev/null
for i in $(seq 240); do [ -f $B/scripts_export/README.md ] && break; sleep 5; done
mkdir -p $W/patches; cp $B/patches/*.patch $W/patches/
cp $B/scripts_export/README.md $W/README.md
cp $B/logs/export_compare.log $B/logs/export_spikes.log $W/
tar -czf $B/export/$NAME.tar.gz -C $B/export_work $NAME
ls -la $B/export/$NAME.tar.gz; du -sh $W
touch $B/markers/EXPORT_DONE
echo "end $(date +%T)"
