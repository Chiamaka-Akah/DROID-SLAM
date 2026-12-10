#!/bin/bash
# Download the TartanAir test set (tools/download_tartanair_test.sh), then drop the archives.
set -o pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate droidslam
B=~/droidslam_demos; R=$B/DROID-SLAM; M=$B/markers; D=$R/datasets/tartanair_test
mkdir -p "$M" "$D"
a=$(df --output=avail -BG / | tail -1 | tr -d 'G ')
echo "TARTAN_START $(date +%T) avail=${a}G"
[ "$a" -ge 60 ] || { echo "LOW_DISK"; touch "$M/TARTAN_FAILED"; exit 1; }
fail() { echo "TARTAN_FAIL: $1 $(date +%T)"; touch "$M/TARTAN_FAILED"; exit 1; }

[ -s "$D/images.tar.gz" ] || gdown --quiet "1N8qoU-oEjRKdaKSrHPWA-xsnRtofR_jJ" --output "$D/images.tar.gz" || fail "gdown images"
echo "images.tar.gz $(du -h "$D/images.tar.gz" | cut -f1) $(date +%T)"
wget -nv -c "https://cmu.box.com/shared/static/3p1sf0eljfwrz4qgbpc6g95xtn2alyfk.zip" -O "$D/groundtruth.zip" || fail "wget groundtruth"
unzip -q -o "$D/groundtruth.zip" -d "$D" || fail "unzip groundtruth"
tar -xzf "$D/images.tar.gz" -C "$D" || fail "untar images"
rm -f "$D/images.tar.gz" "$D/groundtruth.zip"
echo "layout:"; ls "$D"
for x in mono stereo mono_gt stereo_gt; do [ -d "$D/$x" ] || echo "missing $x"; done
echo "mono scenes $(ls "$D/mono" 2>/dev/null | wc -l), stereo scenes $(ls "$D/stereo" 2>/dev/null | wc -l)"
if [ -d "$D/mono" ] && [ -d "$D/mono_gt" ]; then touch "$M/TARTAN_READY"; else touch "$M/TARTAN_FAILED"; fi
echo "TARTAN_DONE $(date +%T) avail=$(df -h --output=avail / | tail -1)"
