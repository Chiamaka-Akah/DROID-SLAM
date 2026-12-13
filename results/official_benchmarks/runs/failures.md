# DROID-SLAM official evals: failure statistics (one run per sequence)

Process failure = an attempt that ended with rc != 0 (crash, SIGKILL, timeout).
Tracking failure (default) = run finished but ATE > 2% of the ground-truth path length.
Any threshold between 0.93% and 2.8% gives the same set; it also equals ATE > 8 cm on ETH3D
(the upper bound of the official ETH3D AUC).

| dataset | sequences | process failures (attempts) | final process failures | tracking failures @2% | failure rate |
|---|---|---|---|---|---|
| tum | 9 | 0 | 0 | 0 | 0% |
| euroc_stereo | 11 | 1 | 0 | 0 | 0% |
| eth3d | 55 | 0 | 0 | 4 | 7% |
| eth3d_dark | 6 | 0 | 0 | 6 | 100% |
| tartan_mono | 16 | 0 | 0 | 0 | 0% |
| tartan_stereo | 16 | 0 | 0 | 0 | 0% |
| **total** | 113 | 1 | 0 | 10 | 9% |

Process-failure attempts: euroc_stereo MH_01_easy, attempt 1 rc=137 (host out of memory), retried once with the same command, rc=0.

## Tracking failures @2%

| dataset | sequence | ATE (m) | GT path (m) | ATE / path |
|---|---|---|---|---|
| eth3d | kidnap_1 | 1.3373 | 14.3 | 9.37% |
| eth3d | einstein_global_light_changes_1 | 0.9662 | 15.1 | 6.38% |
| eth3d | einstein_flashlight | 0.7497 | 16.4 | 4.56% |
| eth3d | einstein_global_light_changes_3 | 1.1287 | 39.9 | 2.83% |
| eth3d_dark | sofa_dark_2 | 1.4079 | 7.0 | 20.14% |
| eth3d_dark | kidnap_dark | 1.2273 | 9.1 | 13.44% |
| eth3d_dark | plant_dark | 0.8792 | 14.5 | 6.07% |
| eth3d_dark | einstein_dark | 1.5626 | 26.1 | 5.98% |
| eth3d_dark | sofa_dark_3 | 1.3504 | 26.2 | 5.16% |
| eth3d_dark | sofa_dark_1 | 1.3450 | 31.6 | 4.25% |

## Sensitivity: tracking failures per threshold

| dataset | >0.5% | >1.0% | >2.0% | >5.0% | max ATE/path (sequence) |
|---|---|---|---|---|---|
| tum | 2 | 0 | 0 | 0 | 0.93% (rgbd_dataset_freiburg1_360) |
| euroc_stereo | 0 | 0 | 0 | 0 | 0.06% (V1_01_easy) |
| eth3d | 4 | 4 | 4 | 2 | 9.37% (kidnap_1) |
| eth3d_dark | 6 | 6 | 6 | 5 | 20.14% (sofa_dark_2) |
| tartan_mono | 1 | 0 | 0 | 0 | 0.66% (ME006) |
| tartan_stereo | 0 | 0 | 0 | 0 | 0.27% (SE004) |
