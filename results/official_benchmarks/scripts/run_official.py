"""Run an official DROID-SLAM evaluation script unchanged, additionally saving
(a) the raw trajectory returned by Droid.terminate() and, if requested,
(b) the keyframe reconstruction in demo.py's save_reconstruction() format.
No algorithm or parameter is changed; saving happens after terminate() returns.

Usage (from the DROID-SLAM repo root):
  DROID_TRAJ_OUT=traj.npy [DROID_RECON_OUT=recon.pt] \
      python run_official.py evaluation_scripts/test_x.py [args...]
"""
import os
import random
import runpy
import sys

import numpy as np
import torch

seed = int(os.environ.get("DROID_SEED", "0"))
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

traj_out = os.environ.get("DROID_TRAJ_OUT")
recon_out = os.environ.get("DROID_RECON_OUT")
sys.path.append("droid_slam")
import droid as _droid_mod  # noqa: E402

_orig_terminate = _droid_mod.Droid.terminate


def _save_reconstruction(droid_obj, path):
    """Same keys as demo.py; full-res disps if --upsample filled them, else 1/8-res."""
    video = droid_obj.video2 if hasattr(droid_obj, "video2") else droid_obj.video
    t = video.counter.value
    disps_up = getattr(video, "disps_up", None)
    dense = disps_up is not None and bool(torch.any(disps_up[:t] != 0))
    if dense:
        images, disps, res = video.images[:t], disps_up[:t], "full"
    else:  # sample image colours at the 1/8-res disparity grid
        images, disps, res = video.images[:t, :, 3::8, 3::8], video.disps[:t], "1/8"
    torch.save({
        "tstamps": video.tstamp[:t].cpu(),
        "images": images.cpu(),
        "disps": disps.cpu(),
        "poses": video.poses[:t].cpu(),
        "intrinsics": video.intrinsics[:t].cpu(),
        "resolution": res,
    }, path)
    print("SAVED_RECON", path, "keyframes", t, "resolution", res, flush=True)


def _terminate_and_save(self, *args, **kwargs):
    traj = _orig_terminate(self, *args, **kwargs)
    if traj_out:
        try:
            arr = np.asarray(traj)
            np.save(traj_out, arr)
            print("SAVED_TRAJ", traj_out, arr.shape, flush=True)
        except Exception as exc:  # saving must never break the official run
            print("SAVE_TRAJ_FAILED", repr(exc), flush=True)
    if recon_out:
        try:
            _save_reconstruction(self, recon_out)
        except Exception as exc:
            print("SAVE_RECON_FAILED", repr(exc), flush=True)
    return traj


_droid_mod.Droid.terminate = _terminate_and_save
print(f"run_official: seed={seed} script={sys.argv[1]}", flush=True)

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
