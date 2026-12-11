# Reproduction and analysis scripts

These files are a copy of the `scripts/`, `tools/` and `configs/` folders of our project repository
[zestcode/Droid_Slam_Project](https://github.com/zestcode/Droid_Slam_Project). In that repository, this repository
(the team fork of DROID-SLAM) is the git submodule `external/DROID-SLAM`. The files are copied unchanged, so they
expect that directory layout:

- about half of the scripts have the project root `D:\Robotics\DroidSLAM` written in;
- the others locate the DROID-SLAM code as `<project root>/external/DROID-SLAM`.

They do not run from inside this repository. To run them, clone the project repository (with `--recursive`), apply
the Windows patches and build as described there and in `project_setup/windows/README.md`, and adjust the hard-coded
root path where needed. They are kept here so that the team can read exactly how our results in `results/` were made.

## Layout

| Path | Content |
|---|---|
| `scripts/` | build, run, evaluation and figure scripts; file names start with the experiment ID (table below) |
| `tools/droid_probe/` | read-only recorder for intermediate variables (features, correlation, flow revisions, BA before/after), with unit tests |
| `configs/` | camera calibration used for TUM fr1 (same values as the official `evaluation_scripts/test_tum.py`) and for NUFR-M3F ISEC cam1 (from the dataset's Kalibr file); the cam1 / cam3 stereo rectification used for the NUFR results (`T-026_nufr_isec_cam1_cam3_stereo.json`, from `cv2.stereoRectify`) |

## Main entry points

- `scripts/run_euroc.py`: one EuRoC sequence with the same settings as the official `evaluation_scripts/test_euroc.py`
  (writes `run.json`, `traj_est.tum`, `ate.json`):

  ```bash
  python scripts/run_euroc.py --seq V1_01_easy --out results/T-003/V1_01_easy_r0 --weights data/weights/droid.pth --disable_vis
  # add --probe L1 to record intermediate variables (several GB per run)
  ```

- `scripts/T-012_run_demo_traj.py`: the flow of the official `demo.py` on a TUM RGB-D sequence, with the full
  trajectory saved for ATE:

  ```bash
  python scripts/T-012_run_demo_traj.py rgbd_dataset_freiburg3_long_office_household
  ```

## Experiments and scripts

| ID | What it does |
|---|---|
| T-001, T-008 | build check and peak GPU memory on all 11 EuRoC sequences |
| T-002 | download and check the EuRoC data |
| T-003 | EuRoC monocular reproduction: 11 sequences x 3 runs, ATE with evo (Sim(3)) |
| T-004 | read-only recorder: checks that recording intermediate variables does not change the result |
| T-005 | frontend: features, correlation lookup, flow revisions; match error against ground-truth epipolar lines |
| T-006 | frame graph: keyframes and edges over time |
| T-007 | bundle adjustment: residual before / after, ATE after each stage (initial guess, local BA, global BA) |
| T-009 | framework figure on the real frame graph |
| T-010, T-011 | official `demo.py` on TUM fr1_desk, fr1_room and fr3_long_office_household; dense colour reconstruction |
| T-012 | demo flow with the full trajectory saved: ATE, runtime, memory |
| T-013 | slide-size trajectory and depth figures |
| T-014 | mapping video: the map revealed keyframe by keyframe, then an orbit |
| T-015 | recorder on the TUM demo: error along the trajectory, global BA, depth against Kinect |
| T-016 - T-018 | error sources: error and 1 s drift over time, the camera frame and image / motion cues at each error peak |
| T-021 | NUFR-M3F ISEC 1st floor: download from the dataset's Google Drive and check the bags |
| T-022, T-024 | NUFR monocular trial runs (`demo.py` flow) on part of cam1; Windows commit-memory logging |
| T-025 | NUFR: extract cam1 from the 5 bags, monocular `demo.py` run on the full sequence |
| T-027 | NUFR: lidar reference trajectory with KISS-ICP, one loop-closure edge and an open3d pose graph |
| `ppt_*.py` | figures for the feature-extraction and correlation slides |
