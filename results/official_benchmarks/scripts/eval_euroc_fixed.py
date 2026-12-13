#!/usr/bin/env python
"""Re-evaluate the saved EuRoC stereo trajectories with the timestamp fix of test_euroc.py.

Bug in the official test_euroc.py --stereo: image_stream() skips cam0 frames that have no cam1
file, so the trajectory has one pose per PAIRED frame, but the evaluation stamps the poses with
ALL cam0 frames. When an unpaired frame exists (first frame of MH_04_difficult and
V2_03_difficult in our download), every later pose is stamped one frame early.
Fix (patches/test_euroc_stereo_stamp_fix.patch): stamp the poses with the paired frames only.

DROID-SLAM is not rerun. The trajectory is the .traj.npy that the wrapper saved from the same
terminate() call the official script evaluated; the evaluation code below is the official block
with the fix applied. Writes <results>/euroc_stereo/<seq>.fixed_eval.log (evo output, like the
official log) and prints official vs fixed RMSE.

Usage: python eval_euroc_fixed.py <repo_dir> <results_dir>
"""
import glob
import os
import re
import sys

import numpy as np
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface
from evo.core import sync
import evo.main_ape as main_ape
from evo.core.metrics import PoseRelation

REPO, RES = sys.argv[1], sys.argv[2]
for traj_file in sorted(glob.glob(os.path.join(RES, "euroc_stereo", "*.traj.npy"))):
    name = os.path.basename(traj_file)
    if ".attempt" in name:
        continue
    seq = name[: -len(".traj.npy")]
    datapath = os.path.join(REPO, "datasets", "EuRoC", seq)
    traj_est = np.load(traj_file)

    images_list = sorted(glob.glob(os.path.join(datapath, 'mav0/cam0/data/*.png')))
    n_cam0 = len(images_list)
    # FIX: only the frames image_stream(stereo=True) actually tracked
    images_list = [x for x in images_list if os.path.isfile(x.replace('cam0', 'cam1'))]
    assert len(images_list) == len(traj_est), (seq, len(images_list), len(traj_est))
    tstamps = [float(x.split('/')[-1][:-4]) for x in images_list]

    traj_est = PoseTrajectory3D(
        positions_xyz=traj_est[:, :3],
        orientations_quat_wxyz=traj_est[:, 3:],
        timestamps=np.array(tstamps))
    traj_ref = file_interface.read_tum_trajectory_file(os.path.join(REPO, "data/euroc_groundtruth", seq + ".txt"))
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    result = main_ape.ape(traj_ref, traj_est, est_name='traj',
                          pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)

    with open(os.path.join(RES, "euroc_stereo", seq + ".fixed_eval.log"), "w") as f:
        f.write(f"# stamp-fixed evaluation of {seq}: {n_cam0} cam0 frames, {len(images_list)} paired "
                f"with cam1 and tracked (DROID-SLAM not rerun; same trajectory as {seq}.log)\n")
        f.write(str(result) + "\n")
    off = re.findall(r"^\s*rmse\s+([0-9.eE+-]+)", open(os.path.join(RES, "euroc_stereo", seq + ".log"),
                                                     errors="ignore").read(), re.M)
    print(f"{seq:18s} cam0 {n_cam0:5d} paired {len(images_list):5d}  official {float(off[-1]):.6f}  "
          f"fixed {result.stats['rmse']:.6f}")
