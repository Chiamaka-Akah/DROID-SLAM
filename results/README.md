# Our results: EuRoC, TUM RGB-D, NUFR-M3F and the official benchmarks

Results of the official DROID-SLAM code and pretrained weights (commit `2dfd39f`, unchanged algorithm and parameters).
The main numbers below come from one Windows laptop GPU (RTX 5070 Ti Laptop, 12 GB). The build setup is in
`project_setup/windows/`, the scripts that produced these files are in `reproduction/`. The full official benchmark
run on a server GPU is summarized in its own section below.

## Main numbers

| Dataset | Sequences | Runs completed | ATE RMSE (Sim(3)) | Paper | Run time per sequence | Peak GPU memory |
|---|---|---|---|---|---|---|
| EuRoC, monocular | 11 (x 3 runs) | 33 / 33 | 0.0222 m (mean of medians) | 0.022 m | 106-282 s | 10.4 GB |
| TUM fr3/long_office_household (demo) | 1 | 2 / 2 | 0.012 m (all 862 input frames) | - | 78.6 s for an 87 s video | 8.1 GB |
| NUFR-M3F ISEC 1st floor, stereo cam1 + cam3, loop closure off | 1 | 1 / 1 | end-point error 0.168 m (0.26 % of the 65 m loop; not ATE, see `nufr_isec_1st_floor/`) | - | 235 s for a 127.5 s video | 7222 MiB |
| NUFR-M3F ISEC 1st floor, monocular cam1, loop closure off | 1 | 2 / 2 | end-point error 1.35 m (2.07 % of the loop) | - | 170 s for a 127.5 s video | 8550 MiB |

- EuRoC monocular matches the paper: mean ATE 0.0222 m vs. 0.022 m; repeat runs differ by at most 0.2 mm.
- On V1_01_easy, ATE drops from 0.197 m (initial guess) to 0.074 m after local BA and to 0.036 m after the first
  global BA; the second global BA pass adds only 0.0001 m.
- GPU memory grows with the number of BA edges; all 11 EuRoC sequences fit in 12 GB (peak 10.4 GB).
- On the TUM office video, the three largest 1 s drift peaks after initialization all happen while the camera turns
  about 2x faster than its average, two of them with strong motion blur. Over the whole video the correlation between
  drift and these cues is weak (|rho| <= 0.28), so they are likely contributors, not proven causes.
- NUFR-M3F has ground truth only at the start and end of the loop (an AprilTag board), so its metric is the end-point
  error after aligning at the start. This only measures drift when loop closure is off. DROID closes loops implicitly:
  its final global BAs connect the last keyframes to the first ones. With those edges removed, stereo ends 0.168 m off
  and monocular 1.35 m off. Monocular is about 8x worse because its scale drifts by about 7 % along the loop.

## Official benchmarks (server, RTX 3090)

All 113 sequences of the official evaluation (TUM fr1, EuRoC stereo, TartanAir test, ETH3D-SLAM train), run with the
official scripts. Details, figures and raw outputs are in `official_benchmarks/`.

| Benchmark | Ours | Paper |
|---|---|---|
| TUM fr1, monocular, mean ATE (9 sequences) | 0.029 m | 0.038 m |
| EuRoC, stereo, mean ATE (11 sequences) | 0.022 m | 0.024 m |
| TartanAir test, monocular Hard, mean ATE (MH000-MH007) | 0.134 m | 0.24 m |
| ETH3D-SLAM train, AUC@8cm (55 sequences) | 356.14 | 340.42 |

- The EuRoC stereo number uses a fix for a timestamp bug in the official evaluation script; the unfixed script
  gives 0.030 m.
- 10 of 113 runs fail (ATE above 2 % of the path length), all on ETH3D: the 6 dark sequences, kidnap_1,
  einstein_flashlight, and two einstein_global_light_changes sequences.

## Folders

| Folder | Content |
|---|---|
| `euroc/figures/` | ATE vs. paper, GPU memory, frame-graph framework, dense map; `frontend/`, `frame_graph/`, `bundle_adjustment/` figures from the recorded internals of V1_01_easy |
| `euroc/trajectories/` | V1_01_easy trajectory after each stage (initial guess, local BA, global BA, all frames); `tum_format/`: all 33 estimated trajectories |
| `euroc/euroc_mono_runs.csv` | every run: ATE, paper ATE, frames, keyframes, run time, peak GPU memory |
| `tum/figures/` | `reconstruction/` (fr1_desk, fr1_room, fr3 office from 3 views), `depth/`, `feature_extraction/`, `error_analysis/` |
| `tum/trajectories/` | fr3 office top view against ground truth; `tum_format/`: the estimated trajectory |
| `tum/videos/` | mapping video (26 s, H.264) and a 4-frame preview |
| `tum/tum_demo_runs.csv` | every TUM demo run: ATE, frames, keyframes, run time, peak GPU memory |
| `nufr_isec_1st_floor/` | NUFR-M3F ISEC 1st floor with loop closure off, stereo and monocular: end-point errors, AprilTag ground truth, trajectories, mono vs stereo figures, mapping videos (own README) |
| `official_benchmarks/` | server run of the official evaluation on 113 sequences: comparison with the paper, failure and error-spike figures, raw outputs, the EuRoC evaluation fix (own README) |

## Trajectory format

The `.tum` files are in TUM format, one pose per line: `timestamp tx ty tz qx qy qz qw` (camera-to-world).
ATE is computed with evo APE on the translation part after a
Sim(3) alignment (`align=True, correct_scale=True`), as in the official `evaluation_scripts/test_euroc.py`.
Ground truth for EuRoC and TUM is not included here; it comes with the datasets. For NUFR-M3F the dataset releases
no ground-truth poses, so we built our own from the AprilTag board (`nufr_isec_1st_floor/ground_truth/`).

## Datasets

- EuRoC MAV: https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets
- TUM RGB-D: https://vision.in.tum.de/data/datasets/rgbd-dataset
- NUFR-M3F: https://arxiv.org/abs/2306.08522

The images shown in the figures and the videos come from these datasets; their use is subject to the licence
given on each dataset's page.
