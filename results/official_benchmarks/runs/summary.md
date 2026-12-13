# DROID-SLAM official evaluations (liyun, GPU1, synchronous, seed 0)

ATE in metres: evo APE translation RMSE (TUM, EuRoC, ETH3D) or the TartanAir
evaluator's ate_score. Means use successful runs only; failures stay listed.

| dataset | runs | ok | mean ATE (ok runs) | extra |
|---|---|---|---|---|
| eth3d | 55 | 55 | 0.0855 | AUC@2cm 61.36, AUC@8cm 356.14 (failed = 0) |
| eth3d_dark | 6 | 6 | 1.2954 |  |
| euroc_stereo | 11 | 11 | 0.0218 |  |
| tartan_mono | 16 | 16 | 0.2434 |  |
| tartan_stereo | 16 | 16 | 0.0774 |  |
| tum | 9 | 9 | 0.0293 |  |

EuRoC stereo ATE comes from the stamp-fixed evaluation (eval_euroc_fixed.py,
patches/test_euroc_stereo_stamp_fix.patch) of the same trajectories; the official script
stamps poses one frame early when a cam0 frame has no cam1 file. The script's own value
is kept in summary.csv as ate_official_script_m.

Reported value = latest attempt. Only crashed runs (rc != 0: error, 137 = SIGKILL /
host out of memory, 124 = timeout) are retried, once, with the same command; the earlier
rc is listed. Runs that finished (rc 0) are never rerun, even when tracking failed.

| dataset | sequence | status | ATE (m) | wall (s) | peak GPU MB | attempts | earlier rc |
|---|---|---|---|---|---|---|---|
| eth3d | cables_1 | ok | 0.0026 | 103 | 8025 | 1 | - |
| eth3d | cables_2 | ok | 0.0057 | 14 | 7091 | 1 | - |
| eth3d | cables_3 | ok | 0.0070 | 35 | 8421 | 1 | - |
| eth3d | camera_shake_1 | ok | 0.0144 | 92 | 11603 | 1 | - |
| eth3d | camera_shake_2 | ok | 0.0155 | 270 | 14507 | 1 | - |
| eth3d | camera_shake_3 | ok | 0.0176 | 74 | 9719 | 1 | - |
| eth3d | ceiling_1 | ok | 0.0229 | 145 | 7587 | 1 | - |
| eth3d | ceiling_2 | ok | 0.0429 | 160 | 9337 | 1 | - |
| eth3d | desk_3 | ok | 0.0057 | 230 | 11693 | 1 | - |
| eth3d | desk_changing_1 | ok | 0.0050 | 338 | 10687 | 1 | - |
| eth3d | einstein_1 | ok | 0.0049 | 29 | 7711 | 1 | - |
| eth3d | einstein_2 | ok | 0.0045 | 103 | 9111 | 1 | - |
| eth3d | einstein_flashlight | ok | 0.7497 | 185 | 10133 | 1 | - |
| eth3d | einstein_global_light_changes_1 | ok | 0.9662 | 70 | 9409 | 1 | - |
| eth3d | einstein_global_light_changes_2 | ok | 0.0039 | 34 | 10117 | 1 | - |
| eth3d | einstein_global_light_changes_3 | ok | 1.1287 | 235 | 10809 | 1 | - |
| eth3d | kidnap_1 | ok | 1.3373 | 74 | 10929 | 1 | - |
| eth3d | large_loop_1 | ok | 0.0127 | 110 | 7709 | 1 | - |
| eth3d | mannequin_1 | ok | 0.0026 | 75 | 7711 | 1 | - |
| eth3d | mannequin_3 | ok | 0.0031 | 71 | 6985 | 1 | - |
| eth3d | mannequin_4 | ok | 0.0060 | 53 | 8457 | 1 | - |
| eth3d | mannequin_5 | ok | 0.0056 | 108 | 10203 | 1 | - |
| eth3d | mannequin_7 | ok | 0.0058 | 79 | 8541 | 1 | - |
| eth3d | mannequin_face_1 | ok | 0.0035 | 35 | 9303 | 1 | - |
| eth3d | mannequin_face_2 | ok | 0.0016 | 40 | 10929 | 1 | - |
| eth3d | mannequin_face_3 | ok | 0.0038 | 73 | 10133 | 1 | - |
| eth3d | mannequin_head | ok | 0.0048 | 104 | 10843 | 1 | - |
| eth3d | motion_1 | ok | 0.0165 | 163 | 10913 | 1 | - |
| eth3d | planar_2 | ok | 0.0014 | 53 | 8473 | 1 | - |
| eth3d | planar_3 | ok | 0.0021 | 73 | 7749 | 1 | - |
| eth3d | plant_1 | ok | 0.0023 | 8 | 6985 | 1 | - |
| eth3d | plant_2 | ok | 0.0049 | 12 | 7747 | 1 | - |
| eth3d | plant_3 | ok | 0.0054 | 18 | 7643 | 1 | - |
| eth3d | plant_4 | ok | 0.0027 | 10 | 6829 | 1 | - |
| eth3d | plant_5 | ok | 0.0050 | 18 | 7781 | 1 | - |
| eth3d | plant_scene_1 | ok | 0.0131 | 54 | 10065 | 1 | - |
| eth3d | plant_scene_2 | ok | 0.0207 | 45 | 7749 | 1 | - |
| eth3d | plant_scene_3 | ok | 0.0056 | 53 | 9371 | 1 | - |
| eth3d | reflective_1 | ok | 0.0019 | 503 | 14829 | 1 | - |
| eth3d | repetitive | ok | 0.0047 | 157 | 10135 | 1 | - |
| eth3d | sfm_bench | ok | 0.0234 | 67 | 8577 | 1 | - |
| eth3d | sfm_garden | ok | 0.0568 | 81 | 7593 | 1 | - |
| eth3d | sfm_house_loop | ok | 0.0655 | 64 | 6985 | 1 | - |
| eth3d | sfm_lab_room_1 | ok | 0.0090 | 32 | 7055 | 1 | - |
| eth3d | sfm_lab_room_2 | ok | 0.0125 | 17 | 6985 | 1 | - |
| eth3d | sofa_1 | ok | 0.0056 | 73 | 9371 | 1 | - |
| eth3d | sofa_2 | ok | 0.0073 | 54 | 9407 | 1 | - |
| eth3d | sofa_3 | ok | 0.0047 | 51 | 8507 | 1 | - |
| eth3d | sofa_4 | ok | 0.0047 | 83 | 10133 | 1 | - |
| eth3d | sofa_shake | ok | 0.0030 | 50 | 10133 | 1 | - |
| eth3d | table_3 | ok | 0.0096 | 64 | 7193 | 1 | - |
| eth3d | table_4 | ok | 0.0072 | 58 | 8473 | 1 | - |
| eth3d | table_7 | ok | 0.0060 | 124 | 10099 | 1 | - |
| eth3d | vicon_light_1 | ok | 0.0068 | 66 | 7361 | 1 | - |
| eth3d | vicon_light_2 | ok | 0.0081 | 53 | 10135 | 1 | - |
| eth3d_dark | einstein_dark | ok | 1.5626 | 104 | 10185 | 1 | - |
| eth3d_dark | kidnap_dark | ok | 1.2273 | 33 | 8579 | 1 | - |
| eth3d_dark | plant_dark | ok | 0.8792 | 61 | 9305 | 1 | - |
| eth3d_dark | sofa_dark_1 | ok | 1.3450 | 80 | 9391 | 1 | - |
| eth3d_dark | sofa_dark_2 | ok | 1.4079 | 13 | 6985 | 1 | - |
| eth3d_dark | sofa_dark_3 | ok | 1.3504 | 63 | 9409 | 1 | - |
| euroc_stereo | MH_01_easy | ok | 0.0124 | 152 | 9537 | 2 | 137 |
| euroc_stereo | MH_02_easy | ok | 0.0118 | 163 | 9255 | 1 | - |
| euroc_stereo | MH_03_medium | ok | 0.0217 | 161 | 9761 | 1 | - |
| euroc_stereo | MH_04_difficult | ok | 0.0428 | 92 | 5801 | 1 | - |
| euroc_stereo | MH_05_difficult | ok | 0.0406 | 99 | 5855 | 1 | - |
| euroc_stereo | V1_01_easy | ok | 0.0368 | 142 | 9205 | 1 | - |
| euroc_stereo | V1_02_medium | ok | 0.0118 | 140 | 10179 | 1 | - |
| euroc_stereo | V1_03_difficult | ok | 0.0191 | 169 | 10697 | 1 | - |
| euroc_stereo | V2_01_easy | ok | 0.0180 | 88 | 5713 | 1 | - |
| euroc_stereo | V2_02_medium | ok | 0.0095 | 171 | 12257 | 1 | - |
| euroc_stereo | V2_03_difficult | ok | 0.0147 | 169 | 9827 | 1 | - |
| tartan_mono | ME000 | ok | 0.3254 | 125 | 9227 | 1 | - |
| tartan_mono | ME001 | ok | 0.0424 | 61 | 7909 | 1 | - |
| tartan_mono | ME002 | ok | 0.3451 | 75 | 8701 | 1 | - |
| tartan_mono | ME003 | ok | 0.4676 | 95 | 8521 | 1 | - |
| tartan_mono | ME004 | ok | 0.4684 | 75 | 8593 | 1 | - |
| tartan_mono | ME005 | ok | 0.1074 | 138 | 10323 | 1 | - |
| tartan_mono | ME006 | ok | 0.9865 | 73 | 9277 | 1 | - |
| tartan_mono | ME007 | ok | 0.0776 | 59 | 8701 | 1 | - |
| tartan_mono | MH000 | ok | 0.0668 | 177 | 11369 | 1 | - |
| tartan_mono | MH001 | ok | 0.0329 | 42 | 8611 | 1 | - |
| tartan_mono | MH002 | ok | 0.0296 | 68 | 7909 | 1 | - |
| tartan_mono | MH003 | ok | 0.0163 | 74 | 9061 | 1 | - |
| tartan_mono | MH004 | ok | 0.0101 | 105 | 11131 | 1 | - |
| tartan_mono | MH005 | ok | 0.5835 | 103 | 8117 | 1 | - |
| tartan_mono | MH006 | ok | 0.2803 | 124 | 9745 | 1 | - |
| tartan_mono | MH007 | ok | 0.0544 | 84 | 9313 | 1 | - |
| tartan_stereo | SE000 | ok | 0.0222 | 141 | 11703 | 1 | - |
| tartan_stereo | SE001 | ok | 0.0589 | 75 | 9435 | 1 | - |
| tartan_stereo | SE002 | ok | 0.0599 | 103 | 10029 | 1 | - |
| tartan_stereo | SE003 | ok | 0.0131 | 90 | 9803 | 1 | - |
| tartan_stereo | SE004 | ok | 0.4387 | 98 | 10839 | 1 | - |
| tartan_stereo | SE005 | ok | 0.0421 | 120 | 9435 | 1 | - |
| tartan_stereo | SE006 | ok | 0.0650 | 137 | 10399 | 1 | - |
| tartan_stereo | SE007 | ok | 0.0459 | 136 | 11793 | 1 | - |
| tartan_stereo | SH000 | ok | 0.0322 | 124 | 10891 | 1 | - |
| tartan_stereo | SH001 | ok | 0.0349 | 90 | 9435 | 1 | - |
| tartan_stereo | SH002 | ok | 0.0407 | 97 | 10073 | 1 | - |
| tartan_stereo | SH003 | ok | 0.0048 | 113 | 10137 | 1 | - |
| tartan_stereo | SH004 | ok | 0.2284 | 86 | 9435 | 1 | - |
| tartan_stereo | SH005 | ok | 0.1070 | 231 | 14519 | 1 | - |
| tartan_stereo | SH006 | ok | 0.0362 | 108 | 11091 | 1 | - |
| tartan_stereo | SH007 | ok | 0.0082 | 207 | 12361 | 1 | - |
| tum | rgbd_dataset_freiburg1_360 | ok | 0.0697 | 29 | 2589 | 1 | - |
| tum | rgbd_dataset_freiburg1_desk | ok | 0.0164 | 21 | 2641 | 1 | - |
| tum | rgbd_dataset_freiburg1_desk2 | ok | 0.0264 | 26 | 2839 | 1 | - |
| tum | rgbd_dataset_freiburg1_floor | ok | 0.0214 | 29 | 2421 | 1 | - |
| tum | rgbd_dataset_freiburg1_plant | ok | 0.0137 | 35 | 3461 | 1 | - |
| tum | rgbd_dataset_freiburg1_room | ok | 0.0496 | 40 | 3013 | 1 | - |
| tum | rgbd_dataset_freiburg1_rpy | ok | 0.0216 | 31 | 2539 | 1 | - |
| tum | rgbd_dataset_freiburg1_teddy | ok | 0.0344 | 46 | 3229 | 1 | - |
| tum | rgbd_dataset_freiburg1_xyz | ok | 0.0104 | 25 | 2491 | 1 | - |
