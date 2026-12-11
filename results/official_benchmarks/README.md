# DROID-SLAM official benchmark reproduction (server run, 2026-12-10)

We ran the official DROID-SLAM code, the official `droid.pth` weights and the official evaluation scripts on 113 sequences from 4 datasets. This folder holds:
- the per-sequence comparison with the paper, and figures;
- per-frame error curves with error-spike frames;
- all raw outputs.

`README_zh.md` is the original Chinese version of this file, with the same content.

## Results vs the paper

The per-sequence tables are in `tables/comparison.md`.

| Benchmark | Ours | Paper | Note |
|---|---|---|---|
| TUM fr1, monocular, mean ATE over 9 sequences | 0.029 m | 0.038 m (Table 4) | 7 of 9 below the paper; floor and room equal it (within 0.001 m) |
| EuRoC, stereo, mean ATE over 11 sequences | 0.022 m | 0.024 m (supp. Table 1) | after fixing a timestamp bug in the official evaluation (see below); the unfixed script gives 0.030 m (MH_04 0.093 m, V2_03 0.055 m) |
| TartanAir test, monocular Hard, mean ATE over MH000–MH007 | 0.134 m | 0.24 m (Table 1) | the paper's mean is dominated by MH005 (1.31 m vs 0.58 m here) |
| TartanAir competition score, mono / stereo | 0.078 / 0.038 | 0.129 / 0.047 (Table 2) | the paper's numbers come from the leaderboard server; units and averaging are not published, so compare roughly only |
| ETH3D-SLAM train, AUC@8cm over 55 sequences | 356.14 | 340.42 (leaderboard, train) | same formula recomputed locally; adding the 6 dark sequences (all failed, 0 each) leaves the total unchanged |
| ETH3D dark, 6 sequences | all fail (ATE 0.88–1.56 m) | not evaluated | sequences commented out in the official script |

TartanAir monocular Easy (ME000–ME007) and all stereo sequences have no per-sequence values in the paper, so the tables list only our results for them.

**Tracking failures.** 10 of 113 runs have ATE above 2% of the ground-truth path length, and all 10 are ETH3D:
- the 6 dark sequences;
- kidnap_1, einstein_flashlight, einstein_global_light_changes_1 and einstein_global_light_changes_3.

The 2% threshold is our suggestion, not part of the paper, and still to be confirmed. Any threshold between 0.93% and 2.8% flags the same runs. On ETH3D they are also the runs above 8 cm, the AUC cut-off.

Figures:
- `tables/compare_tum.png`, `tables/compare_euroc_stereo.png`, `tables/compare_tartan_mono_hard.png`: ours (filled dots) vs the paper (open circles), one figure per dataset.
- `tables/failures.png`: ATE / path length for all 113 runs. Normal runs are grouped one row per dataset; each run above 2% gets its own row.

## Setup

- **Code and weights:**
  - princeton-vl/DROID-SLAM at commit `2dfd39f` (`config/droid_slam_commit.txt`).
  - The SLAM code is unchanged. The only change is in the evaluation: a timestamp fix in `evaluation_scripts/test_euroc.py` (see below; patch `patches/test_euroc_stereo_stamp_fix.patch`, git state in `config/droid_slam_git_status.txt`).
  - Official `droid.pth` weights (sha256 in `config/weights_sha256.txt`).
- **Machine:** one RTX 3090 (24 GB), sequences run one at a time.
  - conda environment `droidslam`, torch 2.7.0+cu126, CUDA 12.4; extensions built for sm_86 only.
  - Full environment: `config/environment.txt` and `config/pip_freeze_droidslam_env.txt`.
- **Parameters:** official script defaults plus `--disable_vis`, without `--upsample`. Argument definitions are in `config/official_script_args.txt`.
- **Seed:** `DROID_SEED=0` for Python, NumPy and PyTorch.
- **Run-to-run variation:** CUDA kernels are still non-deterministic. Two runs of einstein_1 give ATE 4.854 mm and 4.912 mm, with positions differing by at most 0.92 mm. So a single run that differs from the paper by about 1% or less says nothing.
- **Runs:**
  - Each sequence ran once.
  - Only crashed runs (error exit, killed, timeout) were rerun. Runs that finished were never rerun, even when tracking failed.
  - Only EuRoC MH_01 was rerun: the first attempt was killed when the host ran out of RAM, because the official script preloads all frames. The rerun succeeded. The first attempt's files are kept as `*.attempt1.*`.
- **Timeouts:** TUM 30 min, EuRoC 45 min, ETH3D 30 min, TartanAir 40 min per scene.

Official commands, run from the DROID-SLAM repo root through `scripts/run_official.py`. The wrapper only sets the seed and saves the trajectory returned by `terminate()`; it does not change the evaluation.

```
python evaluation_scripts/test_tum.py --datapath=datasets/TUM-RGBD/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_euroc.py --datapath=datasets/EuRoC/<seq> --gt=data/euroc_groundtruth/<seq>.txt --weights=droid.pth --disable_vis --stereo
python evaluation_scripts/test_eth3d.py --datapath=datasets/ETH3D-SLAM/<seq> --weights=droid.pth --disable_vis
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/mono --gt_path datasets/tartanair_test/mono_gt --disable_vis --scene <scene>
python evaluation_scripts/test_tartanair.py --datapath datasets/tartanair_test/stereo --gt_path datasets/tartanair_test/stereo_gt --stereo --disable_vis --scene <scene>
```

3D reconstruction: only ETH3D einstein_1, in one extra run with `--upsample` that is not used for the evaluation (`scripts/vis_job.sh`, `scripts/vis_recon.py`).

## Datasets and input

| Dataset | Mode | Sequences | Source | Ground truth |
|---|---|---|---|---|
| TUM RGB-D fr1 | mono RGB | 9: 360, desk, desk2, floor, plant, room, rpy, teddy, xyz | TUM website | `groundtruth.txt` of each sequence |
| EuRoC | stereo | 11: MH_01–MH_05, V1_01–V1_03, V2_01–V2_03 | ETH Research Collection (official ASL data) | `data/euroc_groundtruth/` in the DROID-SLAM repo |
| ETH3D-SLAM train | RGB-D | 55 from the official list (`tools/evaluate_eth3d.sh`), plus 6 dark sequences that the script comments out | eth3d.net | `groundtruth.txt` of each sequence |
| TartanAir test | mono, stereo | mono ME000–ME007, MH000–MH007; stereo SE000–SE007, SH000–SH007 | test-set links in the DROID-SLAM README, ground truth released by CMU | `mono_gt/`, `stereo_gt/` |

Download scripts: `scripts/dl_main.sh` (TUM, EuRoC, ETH3D) and `scripts/dl_tartan.sh` (TartanAir).

Image resizing, undistortion, stereo rectification and frame subsampling are all done by the official scripts, unchanged. One trajectory row corresponds to:
- **TUM:** every second RGB frame (`rgb[::2]`).
- **EuRoC stereo:** one cam0 image that has a cam1 partner. Tracking uses every second frame, and at the end the official `terminate()` fills in the poses of all frames. The official image loader skips cam0 frames without a cam1 file (1 frame each in MH_04 and V2_03).
- **ETH3D:** one frame in `rgb/` (RGB + depth).
- **TartanAir:** one `<scene>/*.png` for mono, one `image_left/*.png` for stereo.

## Outputs (`runs/<dataset>/<sequence>.*`)

| File | Content |
|---|---|
| `.log` | full output of the official script, including the evo statistics (rmse = ATE) or TartanAir's ate_score / rpe_score / kitti_score |
| `.fixed_eval.log` | EuRoC only: evo statistics of the same trajectory with the fixed evaluation; this is the reported value |
| `.rc` | exit code (0 = finished) |
| `.mem` | GPU memory sampled every second by nvidia-smi (MB) |
| `.traj.npy` | trajectory, N×7 rows `tx ty tz qx qy qz qw`, camera to world, in DROID's own frame and scale (not aligned). Rows map to images as listed above. TartanAir stereo is stored before scaling: the official evaluation first multiplies by `STEREO_SCALE_FACTOR = 2.5` |

Dataset names under `runs/` and `spikes/`: `tum`, `euroc_stereo`, `eth3d` (55 official), `eth3d_dark` (6 dark), `tartan_mono`, `tartan_stereo`.

## Metrics

All metrics and alignments are the paper's. Values are taken directly from the official scripts' output, except for EuRoC, which uses the evaluation with the timestamp fix (see below).

| Dataset | Metric | Alignment |
|---|---|---|
| TUM, EuRoC | ATE RMSE [m]: evo, positions only, timestamps matched within 0.01 s | Sim(3), with scale (`correct_scale=True`) |
| ETH3D | ATE RMSE [m]; the summary is ETH3D's AUC = Σ over sequences of max(0, threshold − ATE[cm]), threshold 8 cm (2 cm also given), failed sequences count 0 | SE(3), no scale (RGB-D) |
| TartanAir | ATE [m]: ATEEvaluator from tartanair_tools | mono Sim(3); stereo multiplied by 2.5 first, no scale |
| TartanAir competition score (paper Table 2) | E = E_rot + 7·E_trans, normalized relative pose errors over segments of 5, 10, …, 40 m (definition from the AIcrowd page). Built here from the official tool's kitti_score (rot in deg/m, trans in m/m) and averaged over the 16 sequences | as above |

Two additions that are not in the paper:
- **Tracking failure:** ATE / ground-truth path length > 2% (see above).
- **Error spikes:** next section.

## Error spikes (`spikes/`)

- **APE:** the per-frame position error, with exactly the official alignment. `spikes/recompute_check.csv` checks that the recomputed ATE equals the reported one for every sequence.
- **Local drift:** for each frame, take a 1 s time window centred on it. The local drift is `|(e[j] − e[i]) − (g[j] − g[i])|`, the estimated displacement across the window minus the ground-truth displacement. TartanAir has no timestamps, so it uses 10 frames.
  - Windows are taken in time, not in rows, so subsampled or dropped frames do not stretch a window.
  - Trajectory rows only include frames with ground truth. Two consecutive rows more than 3× the median frame interval apart count as missing ground truth. Windows across such a gap are not computed; the curves break there and the gap is shaded grey.
- **Why local drift:** APE shows where the error has accumulated; local drift shows where it is produced. So the spikes are picked on the local drift.
- **Spike frames:**
  - Local maxima of the local drift with both neighbours defined (never at a gap edge), at least 3 windows apart; the highest 3 are kept.
  - The reference frame is the one whose local drift is closest to the median, ignoring the first and last 5% of the sequence.
- **Features:** each spike frame is labelled with image features and ground-truth motion, each with its percentile within the sequence:
  - brightness: mean grey level (0–255);
  - sharpness: Laplacian variance after resizing to width 640;
  - FAST corners: at width 640, threshold 20;
  - ground-truth speed and angular speed: central differences, never across a ground-truth gap. TartanAir has no timestamps, so these are per frame.
- **Files:**
  - `spikes/figures/<dataset>/<sequence>.png`: APE and local drift over time on top (grey = no ground truth), the 3 spike frames and 1 reference frame below.
  - `spikes/errors/<dataset>/<sequence>.csv`: per-frame errors (traj_row, image, t, ape_m, drift_1s_m or drift_10rows_m, GT speed, GT angular speed).
  - `spikes/spikes.csv`: every spike and reference frame with its error, image and motion features and their percentiles.
  - `spikes/spike_hints.md`: per dataset, how often each feature (dark, blurred, low texture, fast translation, fast rotation) appears at a spike. This is co-occurrence, not cause.

## Fix to the official EuRoC stereo evaluation

**The bug.** In stereo mode, `test_euroc.py` loads images with `if stereo and not os.path.isfile(imgR): continue`. A cam0 frame without a cam1 partner is therefore skipped, and the trajectory has one pose per paired frame. The evaluation, however, re-lists all cam0 frames for the timestamps and assigns them to the poses in order. Once one cam0 frame lacks a cam1 file, every later pose is stamped with the previous frame's time.

**Where it hit.** In our download, MH_04_difficult (2033 cam0 images, 2032 cam1 images) and V2_03_difficult both lack the cam1 file for their first cam0 frame. So every pose in these two runs is stamped 1 frame (50 ms) early, the comparison with ground truth is off by 50 ms of motion, and the ATE is inflated. The other 9 sequences have a cam1 partner for every frame and give identical numbers before and after the fix.

**The fix.** At evaluation time, use only the timestamps of cam0 frames that have a cam1 partner, the same rule the image loader uses: `patches/test_euroc_stereo_stamp_fix.patch`. The patch is applied to the DROID-SLAM checkout on the server, so later runs there use the fixed evaluation.

**Our numbers.** SLAM was not rerun, because runs are non-deterministic and a rerun would add new differences. `scripts/eval_euroc_fixed.py` re-evaluates the same trajectory (`.traj.npy`, the one the official script evaluated) with the fixed code. The results are in `runs/euroc_stereo/<seq>.fixed_eval.log`.

**Effect.**
- MH_04: 0.093 → 0.043 m (paper 0.048).
- V2_03: 0.055 → 0.015 m (paper 0.017).
- Mean of the 11 sequences: 0.030 → 0.022 m (paper 0.024).

After the fix the numbers are close to the paper. The unfixed outputs of the official script stay in the raw logs under `runs/` and in `tables/euroc_stamp_fix.csv`; `spikes/recompute_check.csv` shows that both the unfixed and the fixed values are reproduced exactly.

## Folder layout

```
README.md                       this file
README_zh.md                    original Chinese version of this file
tables/
  comparison.md                 all comparisons with the paper (start here)
  comparison_tum.csv            TUM fr1 mono, ours / paper per sequence
  comparison_euroc_stereo.csv   EuRoC stereo, after the timestamp fix
  euroc_stamp_fix.csv           EuRoC: official script output / fixed value (reported) / paper
  comparison_tartan_mono.csv    TartanAir mono Hard (MH000-MH007), paper Table 1
  tartan_score_tartan_{mono,stereo}.csv   TartanAir: ATE, segment errors, competition score
  per_sequence_all.csv          all 113 runs: ATE, GT path length, ATE / path, failure flag, wall time, peak GPU memory, attempts
  compare_*.png, failures.png   figures (see above)
spikes/
  figures/<dataset>/<sequence>.png
  errors/<dataset>/<sequence>.csv
  spikes.csv
  spike_hints.md
  recompute_check.csv           recomputed ATE = reported ATE, per sequence (for EuRoC, also the unfixed official value)
runs/<dataset>/<sequence>.*     raw outputs of every run (see Outputs)
runs/summary.{csv,md}, fail_table.csv, failures.md, runs.txt   run summary and failure statistics
recon_einstein_1/               ETH3D einstein_1 dense reconstruction: point cloud (points.ply), renders, trajectory plot
config/                         code version, environment, weight hash, official script arguments
patches/                        the only change to the official code: the EuRoC timestamp fix
scripts/                        download, run, summary and figure scripts
export_*.log                    logs of the table and figure export
```

## Caveats

- **One run per sequence**, and runs are not deterministic (see Setup). Differences under about 1% need repeated runs.
- **GPU memory:** the peak is 14.8 GB (ETH3D reflective_1), and 5 sequences exceed 12 GB. They will not fit on a 12 GB GPU; the paper notes that long ETH3D sequences need 24 GB.
- **Host RAM:** the official EuRoC script preloads the whole sequence into RAM. MH_01 (3682 frames) was killed once on a shared 31 GB host.
- **Spikes:** the spike features are correlations. Finding the cause of an error needs a separate controlled experiment.
- **Not in git:** the full einstein_1 reconstruction with full-resolution images and depth (`up.recon.pt`) is too large and stays on the server (`~/droidslam_demos/results/vis/einstein_1/`). The point cloud `recon_einstein_1/points.ply` is included.
