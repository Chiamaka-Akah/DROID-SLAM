# DROID-SLAM official benchmark reproduction (server run, 2026-12-10)

We ran the official DROID-SLAM code, the official `droid.pth` weights and the official evaluation scripts on 113 sequences from 4 datasets. This folder holds:
- the per-sequence comparison with the paper and the figures;
- per-frame error curves with error-spike frames;
- all raw outputs.

A more detailed write-up in Chinese is in `README_zh.md`.

## Results vs the paper

| Benchmark | Ours | Paper | Note |
|---|---|---|---|
| TUM fr1, monocular, mean ATE over 9 sequences | 0.029 m | 0.038 m (Table 4) | 7 of 9 below the paper; floor and room equal it (within 0.001 m) |
| EuRoC, stereo, mean ATE over 11 sequences | 0.022 m | 0.024 m (supp. Table 1) | after fixing a timestamp bug in the official evaluation (see below); the unfixed script gives 0.030 m |
| TartanAir test, monocular Hard, mean ATE over MH000–MH007 | 0.134 m | 0.24 m (Table 1) | the paper's mean is dominated by MH005 (1.31 m vs 0.58 m here) |
| TartanAir competition score, mono / stereo | 0.078 / 0.038 | 0.129 / 0.047 (Table 2) | the paper's numbers come from the leaderboard server; units and averaging are not published, so compare roughly only |
| ETH3D-SLAM train, AUC@8cm over 55 sequences | 356.14 | 340.42 (leaderboard, train) | same formula recomputed locally |
| ETH3D dark, 6 sequences | all fail (ATE 0.88–1.56 m) | not evaluated | sequences commented out in the official script |

**Tracking failures.** 10 of 113 runs have ATE above 2% of the ground-truth path length, and all 10 are ETH3D:
- the 6 dark sequences;
- kidnap_1, einstein_flashlight, einstein_global_light_changes_1 and einstein_global_light_changes_3.

The 2% threshold is our suggestion and not part of the paper. Any threshold between 0.93% and 2.8% flags the same runs. On ETH3D they are also the runs above 8 cm, the AUC cut-off.

Figures:
- `tables/compare_tum.png`, `tables/compare_euroc_stereo.png`, `tables/compare_tartan_mono_hard.png`: ours (filled dots) vs the paper (open circles), one figure per dataset.
- `tables/failures.png`: ATE / path length for all 113 runs, with the failed runs listed one per row.

## Setup

- **Code and weights:**
  - princeton-vl/DROID-SLAM at commit `2dfd39f` (`config/droid_slam_commit.txt`).
  - The SLAM code is unchanged. The only change is the evaluation timestamp fix below.
  - Official `droid.pth` weights (`config/weights_sha256.txt`).
- **Machine:** one RTX 3090 (24 GB), sequences run one at a time.
  - torch 2.7.0+cu126, CUDA 12.4; extensions built for sm_86 only.
  - Full environment: `config/environment.txt` and `config/pip_freeze_droidslam_env.txt`.
- **Parameters:**
  - Official script defaults plus `--disable_vis`, without `--upsample`. Argument definitions are in `config/official_script_args.txt`.
  - Seed `DROID_SEED=0` for Python, NumPy and PyTorch.
- **Run-to-run variation:** CUDA kernels are still non-deterministic. Two runs of einstein_1 give ATE 4.854 mm and 4.912 mm. So a single run differing from the paper by about 1% means nothing.
- **Runs:**
  - Each sequence ran once.
  - Only crashed runs (error, killed, timeout) were rerun, once. Finished runs were never rerun, even when tracking failed.
  - Only EuRoC MH_01 was rerun: the host ran out of RAM, because the official script preloads all frames. The first attempt's files are kept as `*.attempt1.*`.

Official commands, run from the DROID-SLAM repo root through `scripts/run_official.py`. The wrapper only sets the seed and saves the trajectory returned by `terminate()`.

```
python evaluation_scripts/test_tum.py --datapath=datasets/TUM-RGBD/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_euroc.py --datapath=datasets/EuRoC/<seq> --gt=data/euroc_groundtruth/<seq>.txt --weights=droid.pth --disable_vis --stereo
python evaluation_scripts/test_eth3d.py --datapath=datasets/ETH3D-SLAM/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/mono --gt_path datasets/tartanair_test/mono_gt --disable_vis --scene <scene>
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/stereo --gt_path datasets/tartanair_test/stereo_gt --stereo --disable_vis --scene <scene>
```

### Datasets

| Dataset | Mode | Sequences | Ground truth |
|---|---|---|---|
| TUM RGB-D fr1 | mono | 9: 360, desk, desk2, floor, plant, room, rpy, teddy, xyz | `groundtruth.txt` of each sequence |
| EuRoC | stereo | 11: MH_01–MH_05, V1_01–V1_03, V2_01–V2_03 | `data/euroc_groundtruth/` in the DROID-SLAM repo |
| ETH3D-SLAM train | RGB-D | 55 from the official list (`tools/evaluate_eth3d.sh`), plus 6 dark sequences that the script comments out | `groundtruth.txt` of each sequence |
| TartanAir test | mono, stereo | mono ME000–ME007, MH000–MH007; stereo SE000–SE007, SH000–SH007 | `mono_gt/`, `stereo_gt/` |

Download scripts: `scripts/dl_main.sh` (TUM, EuRoC, ETH3D) and `scripts/dl_tartan.sh` (TartanAir).

## Metrics

All metrics are the paper's, with the paper's alignment. Values are taken directly from the official scripts' output, except for EuRoC (see the timestamp fix below).

| Dataset | Metric | Alignment |
|---|---|---|
| TUM, EuRoC | ATE RMSE [m] (evo, positions, timestamps matched within 0.01 s) | Sim(3) |
| ETH3D | ATE RMSE [m]; summary AUC = Σ max(0, 8 − ATE[cm]) over sequences, failures count 0 (AUC@2cm also given) | SE(3), no scale (RGB-D) |
| TartanAir | ATE [m] (tartanair_tools ATEEvaluator) | mono Sim(3); stereo scaled by 2.5 first, no scale |
| TartanAir competition score | E_rot + 7·E_trans from the official tool's kitti_score, averaged over 16 sequences | as above |

### Error spikes (`spikes/`)

These are our additions, not in the paper.
- **APE:** the per-frame position error, with exactly the official alignment. `spikes/recompute_check.csv` checks that the recomputed ATE equals the reported one for every sequence.
- **Local drift:** for each frame, take a 1 s time window centred on it. The local drift is `|(e[j] − e[i]) − (g[j] − g[i])|`, the estimated displacement across the window minus the ground-truth displacement. TartanAir has no timestamps, so it uses 10 frames.
  - Windows are taken in time, not in rows, so dropped frames do not stretch a window.
  - Two consecutive rows more than 3× the median frame interval apart count as missing ground truth. Windows across such a gap are not computed; the curves break there and the gap is shaded grey.
- **Spike frames:**
  - The spikes are the top 3 local maxima of the local drift, at least 3 windows apart, with both neighbours defined (never at a gap edge).
  - The reference frame is the one whose drift is closest to the median, ignoring the first and last 5% of the sequence.
- **Figures and features:**
  - `spikes/figures/<dataset>/<sequence>.png`: APE and local drift over time on top, the 3 spike frames and the reference frame below.
  - Each spike lists brightness, sharpness (Laplacian variance), FAST corners, ground-truth speed and angular speed, with its percentile within the sequence.
  - `spikes/spike_hints.md` counts how often these features co-occur with spikes. This is correlation, not cause.

## Fix to the official EuRoC stereo evaluation

**The bug.** In stereo mode, `test_euroc.py` loads images with `if stereo and not os.path.isfile(imgR): continue`. A cam0 frame without a cam1 partner is therefore skipped, and the trajectory has one pose per paired frame. The evaluation, however, re-lists all cam0 frames for the timestamps and assigns them to the poses in order. Once one cam0 frame lacks a cam1 file, every later pose is stamped with the previous frame's time.

**Where it hit.** In our download, the first cam0 frame of MH_04_difficult and of V2_03_difficult has no cam1 file. So every pose in these two runs is stamped 1 frame (50 ms) early. The other 9 sequences give identical numbers before and after the fix.

**The fix.**
- At evaluation time, use only the timestamps of cam0 frames that have a cam1 partner: `patches/test_euroc_stereo_stamp_fix.patch`.
- SLAM was not rerun. `scripts/eval_euroc_fixed.py` re-evaluates the same trajectories, and the results are in `runs/euroc_stereo/<seq>.fixed_eval.log`.

**Effect.**
- MH_04: 0.093 → 0.043 m (paper 0.048).
- V2_03: 0.055 → 0.015 m (paper 0.017).
- Mean of the 11 sequences: 0.030 → 0.022 m (paper 0.024).

`tables/euroc_stamp_fix.csv` lists the values before and after the fix.

## Folder layout

```
README.md                       this file
README_zh.md                    detailed write-up (Chinese)
tables/
  comparison.md                 all comparisons with the paper (Chinese headings)
  comparison_tum.csv            TUM fr1 mono, ours / paper per sequence
  comparison_euroc_stereo.csv   EuRoC stereo, after the timestamp fix
  euroc_stamp_fix.csv           EuRoC: official script output / fixed value / paper
  comparison_tartan_mono.csv    TartanAir mono Hard (MH000-MH007), paper Table 1
  tartan_score_tartan_{mono,stereo}.csv   TartanAir: ATE, segment errors, competition score
  per_sequence_all.csv          all 113 runs: ATE, GT path length, ATE / path, failure flag, wall time, peak GPU memory, attempts
  compare_*.png, failures.png   figures (see above)
spikes/
  figures/<dataset>/<sequence>.png
  errors/<dataset>/<sequence>.csv   per-frame errors (traj_row, image, t, ape_m, drift, GT speed, GT angular speed)
  spikes.csv                    every spike / reference frame with its error, image and motion features and percentiles
  spike_hints.md                feature counts at spikes, per dataset
  recompute_check.csv           recomputed ATE = reported ATE, per sequence
runs/<dataset>/<sequence>.*     raw outputs of every run (below)
runs/summary.{csv,md}, fail_table.csv, failures.md, runs.txt   run summary and failure statistics
recon_einstein_1/               ETH3D einstein_1 dense reconstruction: point cloud (points.ply), renders, trajectory plot
config/                         code version, environment, weight hash, official script arguments
patches/                        the EuRoC timestamp fix
scripts/                        download, run, summary and figure scripts
export_*.log                    logs of the table and figure export
```

Dataset names under `runs/` and `spikes/`: `tum`, `euroc_stereo`, `eth3d` (55 official), `eth3d_dark` (6), `tartan_mono`, `tartan_stereo`.

| File in `runs/<dataset>/` | Content |
|---|---|
| `.log` | full output of the official script, including the evo statistics (rmse = ATE) or TartanAir's ate_score / rpe_score / kitti_score |
| `.fixed_eval.log` | EuRoC only: evo statistics of the same trajectory with the fixed evaluation (reported value) |
| `.rc` | exit code (0 = finished) |
| `.mem` | GPU memory sampled every second by nvidia-smi (MB) |
| `.traj.npy` | trajectory, N×7 rows `tx ty tz qx qy qz qw`, camera to world, DROID frame and scale (not aligned). TartanAir stereo is stored before the ×2.5 scale factor |

## Caveats

- **One run per sequence**, and runs are not deterministic. Differences under about 1% need repeated runs.
- **GPU memory:** the peak is 14.8 GB (ETH3D reflective_1), and 5 sequences exceed 12 GB. They will not fit on a 12 GB GPU; the paper notes that long ETH3D sequences need 24 GB.
- **Host RAM:** the official EuRoC script preloads the whole sequence into RAM. MH_01 (3682 frames) was killed once on a shared 31 GB host.
- **Spikes:** the spike features are correlations. Finding the cause of an error needs a controlled experiment.
- **Not in git:** the full einstein_1 reconstruction with full-resolution images and depth (`up.recon.pt`) is too large and stays on the server. The point cloud `recon_einstein_1/points.ply` is included.
