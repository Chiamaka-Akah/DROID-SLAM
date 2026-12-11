#!/bin/bash
# Download EuRoC (ETH Research Collection, 3 zips) and ETH3D-SLAM for the official evals.
set -o pipefail
B=~/droidslam_demos; R=$B/DROID-SLAM; M=$B/markers; T=$B/tmp_dl
mkdir -p "$M" "$T"
need() { local a; a=$(df --output=avail -BG / | tail -1 | tr -d 'G '); [ "$a" -ge "$1" ] || { echo "LOW_DISK avail=${a}G need=${1}G"; return 1; }; }
echo "DL_START $(date +%T) avail=$(df -h --output=avail / | tail -1)"

# ---------------- EuRoC (ASL folders hold cam0 + cam1) ----------------
E=$R/datasets/EuRoC; mkdir -p "$E"
SEQS="MH_01_easy MH_02_easy MH_03_medium MH_04_difficult MH_05_difficult V1_01_easy V1_02_medium V1_03_difficult V2_01_easy V2_02_medium V2_03_difficult"
for p in machine_hall:7b2419c1-62b5-4714-b7f8-485e5fe3e5fe vicon_room1:02ecda9a-298f-498b-970c-b7c44334d880 vicon_room2:ea12bc01-3677-4b4c-853d-87c7870b8c44; do
  n=${p%%:*}; id=${p##*:}
  need 40 || break
  echo "EUROC $n download $(date +%T)"
  wget -nv -c "https://www.research-collection.ethz.ch/server/api/core/bitstreams/$id/content" -O "$T/$n.zip" || { echo "EUROC $n wget failed"; continue; }
  echo "EUROC $n unzip $(date +%T) size=$(du -h "$T/$n.zip" | cut -f1)"
  mkdir -p "$T/$n"
  unzip -q -o "$T/$n.zip" -d "$T/$n" || { echo "EUROC $n unzip failed"; continue; }
  rm -f "$T/$n.zip"
  find "$T/$n" -name '*.zip' | while read -r z; do mkdir -p "${z%.zip}"; unzip -q -o "$z" -d "${z%.zip}" && rm -f "$z"; done
  echo "EUROC $n layout:"; find "$T/$n" -maxdepth 4 -type d | head -20
  for s in $SEQS; do
    [ -d "$E/$s/mav0" ] && continue
    m=$(find "$T/$n" -type d -name mav0 -path "*$s*" | head -1)
    [ -n "$m" ] && mkdir -p "$E/$s" && mv "$m" "$E/$s/" && echo "EUROC placed $s"
  done
  rm -rf "${T:?}/$n"
done
have=0; : > "$M/EUROC_MISSING"
for s in $SEQS; do
  if [ -d "$E/$s/mav0/cam0/data" ] && [ -d "$E/$s/mav0/cam1/data" ]; then have=$((have+1)); else echo "$s" >> "$M/EUROC_MISSING"; fi
done
echo "EUROC have=$have/11 $(date +%T)"
[ $have -gt 0 ] && touch "$M/EUROC_READY" || touch "$M/EUROC_FAILED"

# ---------------- ETH3D-SLAM (mono + rgbd zips, as tools/download_eth3d.sh) ----------------
H=$R/datasets/ETH3D-SLAM; mkdir -p "$H"
RAW=~/benchmark/data/raw/eth3d_slam   # read-only copies of 6 sequences: link, never write
for d in "$RAW"/*/; do s=$(basename "$d"); [ -f "$d/calibration.txt" ] && [ ! -e "$H/$s" ] && ln -s "${d%/}" "$H/$s" && echo "ETH3D linked $s"; done
LIST=$(sed -n '/^evalset=(/,/^)/p' "$R/tools/download_eth3d.sh" | grep -v -E '^evalset|^\)|#' | tr -d ' ')
for s in $LIST; do
  [ -d "$H/$s/rgb" ] && [ -d "$H/$s/depth" ] && [ -f "$H/$s/groundtruth.txt" ] && continue
  need 15 || break
  for m in mono rgbd; do
    z=$T/${s}_${m}.zip
    wget -nv -c "https://www.eth3d.net/data/slam/datasets/${s}_${m}.zip" -O "$z" && unzip -q -o "$z" -d "$H" && rm -f "$z" || echo "ETH3D $s $m failed"
  done
  echo "ETH3D got $s $(date +%T)"
done
have=0; : > "$M/ETH3D_MISSING"
for s in $LIST; do
  if [ -d "$H/$s/rgb" ] && [ -d "$H/$s/depth" ] && [ -f "$H/$s/calibration.txt" ] && [ -f "$H/$s/groundtruth.txt" ]; then have=$((have+1)); else echo "$s" >> "$M/ETH3D_MISSING"; fi
done
echo "ETH3D have=$have/$(echo $LIST | wc -w) $(date +%T)"
[ $have -gt 0 ] && touch "$M/ETH3D_READY" || touch "$M/ETH3D_FAILED"
echo "DL_MAIN_DONE $(date +%T) avail=$(df -h --output=avail / | tail -1)"
