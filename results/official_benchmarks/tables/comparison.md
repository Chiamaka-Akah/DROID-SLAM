# DROID-SLAM reproduction vs the paper

Each sequence ran once (official scripts, official weights, DROID_SEED=0). DROID-SLAM varies from run to run on the same input (einstein_1: ATE 4.854 / 4.912 mm over two runs, about ±1%), so a single run that differs from the paper by a few millimetres does not mean the implementation is wrong.

## TUM-RGBD fr1 (monocular)

Metric: ATE RMSE [m], Sim(3) alignment; paper values from: paper Table 4.

| Sequence | Ours ATE [m] | Paper ATE [m] | Diff [m] | Ours / paper |
|---|---|---|---|---|
| rgbd_dataset_freiburg1_360 | 0.0697 | 0.111 | -0.0413 | 0.63 |
| rgbd_dataset_freiburg1_desk | 0.0164 | 0.018 | -0.0016 | 0.91 |
| rgbd_dataset_freiburg1_desk2 | 0.0264 | 0.042 | -0.0156 | 0.63 |
| rgbd_dataset_freiburg1_floor | 0.0214 | 0.021 | +0.0004 | 1.02 |
| rgbd_dataset_freiburg1_plant | 0.0137 | 0.016 | -0.0023 | 0.85 |
| rgbd_dataset_freiburg1_room | 0.0496 | 0.049 | +0.0006 | 1.01 |
| rgbd_dataset_freiburg1_rpy | 0.0216 | 0.026 | -0.0044 | 0.83 |
| rgbd_dataset_freiburg1_teddy | 0.0344 | 0.048 | -0.0136 | 0.72 |
| rgbd_dataset_freiburg1_xyz | 0.0104 | 0.012 | -0.0016 | 0.87 |
| **Mean** | **0.0293** | **0.038** | -0.0087 | 0.77 |

## EuRoC (stereo, timestamp bug fixed)

Metric: ATE RMSE [m], Sim(3) alignment; paper values from: supplementary Table 1.

| Sequence | Ours ATE [m] | Paper ATE [m] | Diff [m] | Ours / paper |
|---|---|---|---|---|
| MH_01_easy | 0.0124 | 0.015 | -0.0026 | 0.83 |
| MH_02_easy | 0.0118 | 0.013 | -0.0012 | 0.91 |
| MH_03_medium | 0.0217 | 0.035 | -0.0133 | 0.62 |
| MH_04_difficult | 0.0428 | 0.048 | -0.0052 | 0.89 |
| MH_05_difficult | 0.0406 | 0.040 | +0.0006 | 1.02 |
| V1_01_easy | 0.0368 | 0.037 | -0.0002 | 0.99 |
| V1_02_medium | 0.0118 | 0.011 | +0.0008 | 1.08 |
| V1_03_difficult | 0.0191 | 0.020 | -0.0009 | 0.96 |
| V2_01_easy | 0.0180 | 0.018 | +0.0000 | 1.00 |
| V2_02_medium | 0.0095 | 0.015 | -0.0055 | 0.63 |
| V2_03_difficult | 0.0147 | 0.017 | -0.0023 | 0.86 |
| **Mean** | **0.0217** | **0.024** | -0.0023 | 0.91 |

The EuRoC values come from the evaluation with the timestamp bug fixed (SLAM was not rerun and the trajectories are unchanged; see "Fix to the official EuRoC stereo evaluation" in the README). In stereo mode, the official test_euroc.py skips cam0 frames that have no cam1 file but still stamps the poses with the timestamps of all cam0 frames. In a sequence whose first cam0 frame has no cam1 file, every pose is therefore 1 frame (50 ms) early. Affected sequences, official script output → fixed:
- MH_04_difficult: 0.0927 → 0.0428 m (paper 0.048)
- V2_03_difficult: 0.0550 → 0.0147 m (paper 0.017)

The other sequences have a cam1 partner for every frame and give the same values before and after the fix. Per-sequence values: euroc_stamp_fix.csv.

## TartanAir test, monocular, Hard (MH000-MH007)

Metric: ATE [m], tartanair_tools, Sim(3) alignment; paper values from: paper Table 1.

| Sequence | Ours ATE [m] | Paper ATE [m] | Diff [m] | Ours / paper |
|---|---|---|---|---|
| MH000 | 0.0668 | 0.080 | -0.0132 | 0.84 |
| MH001 | 0.0329 | 0.050 | -0.0171 | 0.66 |
| MH002 | 0.0296 | 0.040 | -0.0104 | 0.74 |
| MH003 | 0.0163 | 0.020 | -0.0037 | 0.82 |
| MH004 | 0.0101 | 0.010 | +0.0001 | 1.01 |
| MH005 | 0.5835 | 1.310 | -0.7265 | 0.45 |
| MH006 | 0.2803 | 0.300 | -0.0197 | 0.93 |
| MH007 | 0.0544 | 0.070 | -0.0156 | 0.78 |
| **Mean** | **0.1342** | **0.240** | -0.1058 | 0.56 |

## TartanAir test, monocular (16 sequences)

The paper gives only the overall competition score (Table 2); the monocular Hard subset also has per-sequence ATE (table above). The Easy subset and stereo have no per-sequence values in the paper.

| Sequence | ATE [m] | Segment error rot [deg/m] | Segment error trans [m/m] | Competition score E_rot+7·E_trans |
|---|---|---|---|---|
| ME000 | 0.3254 | 0.0127 | 0.0112 | 0.0908 |
| ME001 | 0.0424 | 0.0057 | 0.0024 | 0.0221 |
| ME002 | 0.3451 | 0.0154 | 0.0151 | 0.1209 |
| ME003 | 0.4676 | 0.0136 | 0.0159 | 0.1249 |
| ME004 | 0.4684 | 0.0210 | 0.0153 | 0.1282 |
| ME005 | 0.1074 | 0.0120 | 0.0073 | 0.0630 |
| ME006 | 0.9865 | 0.0411 | 0.0255 | 0.2193 |
| ME007 | 0.0776 | 0.0150 | 0.0047 | 0.0483 |
| MH000 | 0.0668 | 0.0081 | 0.0035 | 0.0325 |
| MH001 | 0.0329 | 0.0324 | 0.0043 | 0.0629 |
| MH002 | 0.0296 | 0.0057 | 0.0020 | 0.0198 |
| MH003 | 0.0163 | 0.0171 | 0.0016 | 0.0286 |
| MH004 | 0.0101 | 0.0130 | 0.0008 | 0.0188 |
| MH005 | 0.5835 | 0.0140 | 0.0139 | 0.1112 |
| MH006 | 0.2803 | 0.0149 | 0.0159 | 0.1263 |
| MH007 | 0.0544 | 0.0068 | 0.0029 | 0.0273 |
| **Mean** | **0.2434** | | | **0.0778** (paper 0.129) |

Competition score: the AIcrowd page defines E = E_rot + β·E_trans with β = 7 and segment lengths {5, 10, ..., 40} m, with a global scale alignment first for monocular; it does not give the units or how the average is taken. Here the score is built with this formula from the kitti_score of the official tartanair_tools (rot in deg/m, trans in m/m, already printed by the official test script) and averaged over the 16 sequences, so it compares only roughly with paper Table 2.

## TartanAir test, stereo (16 sequences)

The paper gives only the overall competition score (Table 2); the monocular Hard subset also has per-sequence ATE (table above). The Easy subset and stereo have no per-sequence values in the paper.

| Sequence | ATE [m] | Segment error rot [deg/m] | Segment error trans [m/m] | Competition score E_rot+7·E_trans |
|---|---|---|---|---|
| SE000 | 0.0222 | 0.0054 | 0.0011 | 0.0130 |
| SE001 | 0.0589 | 0.0046 | 0.0033 | 0.0279 |
| SE002 | 0.0599 | 0.0091 | 0.0026 | 0.0270 |
| SE003 | 0.0131 | 0.0077 | 0.0013 | 0.0170 |
| SE004 | 0.4387 | 0.0492 | 0.0205 | 0.1925 |
| SE005 | 0.0421 | 0.0077 | 0.0022 | 0.0230 |
| SE006 | 0.0650 | 0.0122 | 0.0030 | 0.0334 |
| SE007 | 0.0459 | 0.0119 | 0.0021 | 0.0263 |
| SH000 | 0.0322 | 0.0093 | 0.0015 | 0.0201 |
| SH001 | 0.0349 | 0.0140 | 0.0026 | 0.0325 |
| SH002 | 0.0407 | 0.0100 | 0.0021 | 0.0247 |
| SH003 | 0.0048 | 0.0092 | 0.0005 | 0.0127 |
| SH004 | 0.2284 | 0.0248 | 0.0071 | 0.0742 |
| SH005 | 0.1070 | 0.0163 | 0.0032 | 0.0386 |
| SH006 | 0.0362 | 0.0112 | 0.0022 | 0.0267 |
| SH007 | 0.0082 | 0.0095 | 0.0010 | 0.0164 |
| **Mean** | **0.0774** | | | **0.0379** (paper 0.047) |

Competition score: the AIcrowd page defines E = E_rot + β·E_trans with β = 7 and segment lengths {5, 10, ..., 40} m, with a global scale alignment first for monocular; it does not give the units or how the average is taken. Here the score is built with this formula from the kitti_score of the official tartanair_tools (rot in deg/m, trans in m/m, already printed by the official test script) and averaged over the 16 sequences, so it compares only roughly with paper Table 2.

## ETH3D-SLAM (RGB-D, train)

Metric: ETH3D's official AUC = Σ over sequences of max(0, threshold − ATE[cm]), with ATE after SE(3) alignment (no scale); failed sequences count 0.
The paper gives only the total submitted to the official leaderboard (train 340.42) and no per-sequence values; per-sequence values are in per_sequence_all.csv.

| Scope | Sequences | AUC@8cm | AUC@2cm | Paper AUC (train) |
|---|---|---|---|---|
| Official script list (evaluate_eth3d.sh) | 55 | 356.14 | 61.36 | 340.42 |
| Plus the 6 dark sequences | 61 | 356.14 | 61.36 | |

Note: the paper's leaderboard score is computed on the server, and the leaderboard defines the sequence set and thresholds. Here the same formula is recomputed locally, so the comparison is approximate.

