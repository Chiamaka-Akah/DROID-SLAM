# NUFR-M3F, ISEC building, 1st floor

First results of the official DROID-SLAM code (commit `2dfd39f`, pretrained weights, unchanged algorithm and
parameters) on a real robot sequence from the NUFR-M3F dataset ([arXiv 2306.08522](https://arxiv.org/abs/2306.08522)),
run on the same Windows laptop GPU as the EuRoC / TUM results (RTX 5070 Ti Laptop, 12 GB).

**Status:** monocular run done; lidar reference trajectory done; accuracy against the reference and the stereo run
are the next step (see the end of this page).

## Data

- Sequence: ISEC 1st floor loop, 5 ROS bags, 43 GB in total, 127.5 s. The robot drives one loop and comes back to
  the AprilTag sheet it started at.
- Cameras: front array of five FLIR cameras `cam0` ... `cam4` (left to right, about 0.164 m apart), 720 x 540,
  20 Hz, hardware-synchronised. Calibration: the dataset's Kalibr file `cams_calib.yaml` (pinhole + radtan).
- Lidar: Ouster OS-128, 10 Hz, `/ouster/points`.
- The dataset's own ground truth uses AprilTags seen only at the start and the end of each floor, so it gives an
  end-point error, not a per-frame trajectory. That is why we built a lidar reference (section 2).

## The ground-truth problem

NUFR-M3F has no per-frame ground-truth trajectory for this sequence, so the usual ATE against ground truth (as for
EuRoC and TUM) cannot be computed directly.

- The paper's ground truth is fiducial-marker based: an AprilTag sheet near the elevator is seen only during the
  first ~1 s and the last ~13 s of the floor. The paper aligns each method at the start with the tag pose and reports
  only the position error at the end (loop closure disabled). This gives one number per run, not an error along the
  trajectory.
- The tag size and the exact evaluation script are not published, and the released data contains no ground-truth
  poses, so even this end-point number is not directly reproducible.
- LEGO-LOAM lidar odometry is used in the paper only as a qualitative pseudo ground truth (for the approximate
  trajectory lengths); those trajectories are not released either.
- The dataset gives no lidar-camera extrinsics (no `/tf_static` in the bags, only the camera Kalibr file), so a
  lidar trajectory cannot be turned into a camera trajectory exactly.

Our workaround: build our own lidar reference (section 2) and evaluate camera trajectories against it with an
alignment that also fits the constant lidar-to-camera lever arm. This is a reference, not survey-grade ground truth:
its own error (a few cm of jitter, drift corrected by a single loop edge) sets a floor on the errors we can measure.

## 1. Monocular DROID-SLAM on cam1 (full sequence)

Official `demo.py` flow with its default parameters (stride 3); cam1 intrinsics and radtan distortion from the
Kalibr file (`reproduction/configs/T-022_nufr_isec_cam1.txt`, `demo.py` undistorts the images itself).

| | |
|---|---|
| Frames | 2551 in the sequence, 851 fed (stride 3) |
| Keyframes | 91 (buffer 512) |
| Run time | 76.8 s for 127.5 s of video (tracking 45.3 s, 18.8 fps; final global BA and pose filling 28.3 s) |
| Peak GPU memory | 4946 MiB reserved (40 % of the 12 GB card) |
| Trajectory | all 851 poses finite; path length 17.2 DROID units (monocular, so no metric scale) |
| Start-end gap | 1.4 % of the path length |

- The trajectory closes into one loop (`figures/mono_cam1_topdown.png`), and the first and last frames show the
  same AprilTag sheet (`figures/mono_first_last_frames.jpg`). This is consistent with returning to the start, but
  it is not an accuracy number.
- Windows note: an earlier attempt ran out of memory. On Windows, CUDA allocations also count against the system
  commit limit (RAM + page file); DROID-SLAM takes about 9 GiB of commit at start-up and the amount stays flat
  afterwards. With about 20 GiB of free commit the full sequence runs without problems.

## 2. Lidar reference trajectory

KISS-ICP 1.3.0 with its default configuration (deskewing on, max range 100 m, 1.0 m voxels) on all 1276 Ouster
scans, plus one loop-closure edge (ICP between the first and the last scan) and an open3d pose-graph optimisation.

| | |
|---|---|
| Poses | 1276, all finite, 10 Hz; time = header stamp + largest per-point time (end of the sweep, as KISS-ICP deskews to it) |
| Odometry drift before loop closure | 0.027 m and 0.21 deg over the loop (0.03 % of the path) |
| Loop ICP | fitness 0.89; walls and pillars of the first and last scans coincide (`figures/lidar_loop_check.png`) |
| Path length | 83.6 m with the 10 Hz poses, about 74 m when sampled at 1 Hz; the difference is accumulated high-frequency jitter of about 3.5 cm RMS. The paper lists about 65 m as an approximate length. |
| Camera frames covered | 850 of the 851 fed cam1 frames fall inside the lidar time range |

Things to keep in mind:

- This is the trajectory of the lidar centre, not of a camera. The dataset does not provide lidar-camera
  extrinsics, so the evaluation will fit a constant lever arm (lidar to camera offset) together with the alignment.
- The reference is still being double-checked (loop ICP from several perturbed starts, point-to-plane residuals,
  jitter). Our first set of acceptance thresholds for it was badly chosen (path-length window, a point-to-point
  RMSE threshold, no far-range crop of the map), so treat it as a good but not yet fully verified reference.
- The world frame is the first lidar frame; the trajectory has about 0.7 m of height variation, probably a small
  tilt of that frame (about 1.5 deg), which a rigid alignment removes.
- The reference map (7.3 M points, 176 MB PLY) is not included because it is too large for GitHub.

## 3. Next: official stereo

DROID-SLAM's stereo mode is only used in `evaluation_scripts/test_euroc.py`; `demo.py` is monocular only. In
stereo mode each keyframe gets an extra edge from its left image to its own right image, with the relative pose
fixed to the baseline; in bundle adjustment that edge only updates depth, and the metric scale reaches the poses
through the normal edges between frames.

- Cameras: cam1 (left) and cam3 (right), the stereo pair used in the NUFR paper (Sec. V-A). From the Kalibr file
  the baseline is 0.328 m and the two optical axes differ by 0.32 deg; the output is scaled by B / 0.1 = 3.284 to
  get metres.
- Plan: rectify with `cv2.stereoRectify` from the Kalibr file, run the `test_euroc.py` stereo flow and the same flow
  without `--stereo` (monocular baseline), and evaluate both against the lidar reference (ATE, and whether the
  stereo scale is metric).

## Files

| Path | Content |
|---|---|
| `figures/mono_cam1_topdown.png` | monocular cam1 trajectory, top view (DROID units) |
| `figures/mono_first_last_frames.jpg` | first and last fed frames (same AprilTag sheet) |
| `figures/lidar_reference_map_topdown.png` | lidar reference map and trajectory, top view |
| `figures/lidar_loop_check.png` | first scan and last scan after the loop ICP, top view |
| `trajectories/mono_cam1_full.tum` | monocular cam1 trajectory, 851 poses, DROID units, camera-to-world |
| `trajectories/lidar_reference.tum` | lidar reference after loop closure, 1276 poses, metres, lidar-to-world |
| `trajectories/lidar_odometry.tum` | raw KISS-ICP odometry before loop closure |

All `.tum` files: `timestamp tx ty tz qx qy qz qw`, timestamps in seconds (ROS header time). The scripts are in
`reproduction/scripts/` (IDs T-021 to T-027, see `reproduction/README.md`).

The camera images in the figures come from the NUFR-M3F dataset; their use is subject to the dataset's licence.
