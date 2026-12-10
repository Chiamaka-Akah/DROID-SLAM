"""Headless visualisation of a saved DROID-SLAM reconstruction (ETH3D / TUM layout).

Point filtering follows the official view_reconstruction.py (depth_filter, thresh,
count, disp > 0.25 * mean). The trajectory is aligned to ground truth the same way
as the official eval (evo Umeyama, SE3 for RGB-D / stereo, Sim3 with --scale).
Outputs: points.ply, traj.ply, render_*.png, traj.png, vis_stats.json.
Run from the DROID-SLAM repo root.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.append("droid_slam")
import droid_backends  # noqa: E402
from lietorch import SE3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--recon", required=True)
ap.add_argument("--traj", required=True, help="N x 7 [t, q_xyzw] from Droid.terminate()")
ap.add_argument("--data", required=True, help="sequence dir with rgb/ and groundtruth.txt")
ap.add_argument("--out", required=True)
ap.add_argument("--filter_thresh", type=float, default=0.005)
ap.add_argument("--filter_count", type=int, default=3)
ap.add_argument("--scale", action="store_true", help="Sim3 alignment (monocular)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------------- point cloud, as in view_reconstruction.py ----------------
blob = torch.load(args.recon)
images = blob["images"].cuda()
disps = blob["disps"].cuda()
poses = blob["poses"].cuda()
intr = blob["intrinsics"].cuda()
if blob.get("resolution", "full") == "full":
    images, disps, K = images[..., ::2, ::2], disps[..., ::2, ::2], 4 * intr[0]
else:
    K = intr[0]
disps = disps.contiguous()
index = torch.arange(len(images), device="cuda")
thresh = args.filter_thresh * torch.ones_like(disps.mean(dim=[1, 2]))
points = droid_backends.iproj(SE3(poses).inv().data, disps, K)
colors = images[:, [2, 1, 0]].permute(0, 2, 3, 1) / 255.0
counts = droid_backends.depth_filter(poses, disps, K, index, thresh)
mask = (counts >= args.filter_count) & (disps > 0.25 * disps.mean())
P = points[mask].cpu().numpy().astype(np.float64)
C = colors[mask].cpu().numpy()
kf_c2w = SE3(poses).inv().matrix().cpu().numpy()

# ---------------- align trajectory to GT (same as the official eval) ----------------
from evo.core import sync  # noqa: E402
from evo.core.trajectory import PoseTrajectory3D  # noqa: E402
from evo.tools import file_interface  # noqa: E402

traj = np.load(args.traj)
names = sorted(glob.glob(os.path.join(args.data, "rgb", "*.png")))
tstamps = np.array([float(os.path.basename(n)[:-4]) for n in names])[: len(traj)]
est = PoseTrajectory3D(positions_xyz=traj[:, :3],
                       orientations_quat_wxyz=traj[:, [6, 3, 4, 5]], timestamps=tstamps)
ref = file_interface.read_tum_trajectory_file(os.path.join(args.data, "groundtruth.txt"))
ref, est = sync.associate_trajectories(ref, est)
r, t, s = est.align(ref, correct_scale=args.scale)
err = np.linalg.norm(est.positions_xyz - ref.positions_xyz, axis=1)
ate = float(np.sqrt(np.mean(err ** 2)))


def to_gt(x):
    return s * x @ r.T + t


P = to_gt(P)
kf_centers = to_gt(kf_c2w[:, :3, 3])
kf_fwd = kf_c2w[:, :3, 2] @ r.T
E, G = est.positions_xyz, ref.positions_xyz


# ---------------- exports ----------------
def write_ply(path, xyz, rgb):
    rgb8 = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb8[:, 0], rgb8[:, 1], rgb8[:, 2]
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(rec.tobytes())


def densify(poly, n=30):
    if len(poly) < 2:
        return poly
    a, b = poly[:-1], poly[1:]
    w = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    return (a[:, None] * (1 - w) + b[:, None] * w).reshape(-1, 3)


RED, GREEN = np.array([0.9, 0.1, 0.1]), np.array([0.1, 0.8, 0.1])
write_ply(os.path.join(args.out, "points.ply"), P, C)
dE, dG = densify(E), densify(G)
write_ply(os.path.join(args.out, "traj.ply"), np.vstack([dE, dG]),
          np.vstack([np.tile(RED, (len(dE), 1)), np.tile(GREEN, (len(dG), 1))]))


# ---------------- headless splat renderer ----------------
def render(eye, target, W=1280, H=960, fov=60.0, up_hint=None):
    z = target - eye
    z /= np.linalg.norm(z)
    up = up_hint if up_hint is not None else np.array([0.0, -1.0, 0.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, np.array([1.0, 0, 0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    f = 0.5 * W / np.tan(np.radians(fov) / 2)
    img = np.full((H, W, 3), 1.0)

    def splat(X, col, size, ztest=True):
        Xc = (X - eye) @ R.T
        ok = Xc[:, 2] > 1e-3
        Xc, cc = Xc[ok], col[ok]
        u = (f * Xc[:, 0] / Xc[:, 2] + W / 2).astype(int)
        v = (f * Xc[:, 1] / Xc[:, 2] + H / 2).astype(int)
        order = np.argsort(-Xc[:, 2]) if ztest else np.arange(len(u))
        u, v, cc = u[order], v[order], cc[order]
        for du in range(size):
            for dv in range(size):
                uu, vv = u + du, v + dv
                m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                img[vv[m], uu[m]] = cc[m]

    splat(P, C, 2)
    splat(dG, np.tile(GREEN, (len(dG), 1)), 3, ztest=False)
    splat(dE, np.tile(RED, (len(dE), 1)), 3, ztest=False)
    return img


lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
centre = 0.5 * (lo + hi)
extent = float(np.linalg.norm(hi - lo))
cam_mean = kf_centers.mean(axis=0)
view_dir = -kf_fwd.mean(axis=0)
view_dir /= np.linalg.norm(view_dir)
# plane of camera motion: normal = smallest principal axis of keyframe centres
_, _, vt = np.linalg.svd(kf_centers - cam_mean)
normal = vt[2] if np.dot(vt[2], view_dir) >= 0 else -vt[2]
down = np.mean(kf_c2w[:, :3, 1] @ r.T, axis=0)  # mean camera "down" axis

views = {
    "camera_view": (cam_mean + 0.6 * extent * view_dir, down),
    "oblique": (centre + 0.9 * extent * (view_dir - 0.6 * down) / np.linalg.norm(view_dir - 0.6 * down), down),
    "top": (centre - 1.1 * extent * down / np.linalg.norm(down), view_dir),
}
import cv2  # noqa: E402

for name, (eye, up_hint) in views.items():
    img = render(eye, centre, up_hint=up_hint)
    cv2.imwrite(os.path.join(args.out, f"render_{name}.png"), (img[..., ::-1] * 255).astype(np.uint8))

# ---------------- trajectory plot ----------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_, _, vt2 = np.linalg.svd(G - G.mean(axis=0))
a1, a2 = vt2[0], vt2[1]
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].plot(G @ a1, G @ a2, "g-", lw=2, label="ground truth")
ax[0].plot(E @ a1, E @ a2, "r-", lw=1.2, label="DROID-SLAM (aligned)")
ax[0].set_aspect("equal")
ax[0].set_title("trajectory, projected on its main plane (m)")
ax[0].legend()
ax[1].plot(ref.timestamps - ref.timestamps[0], 100 * err, "k-")
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("position error (cm)")
ax[1].set_title(f"ATE RMSE {100 * ate:.2f} cm ({'Sim3' if args.scale else 'SE3'} alignment)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "traj.png"), dpi=120)

stats = dict(points=int(len(P)), keyframes=int(len(poses)), resolution=blob.get("resolution"),
             frames=int(len(traj)), associated=int(len(err)), ate_rmse_m=ate,
             align_scale=float(s), filter_thresh=args.filter_thresh, filter_count=args.filter_count)
json.dump(stats, open(os.path.join(args.out, "vis_stats.json"), "w"), indent=1)
print("VIS_STATS", json.dumps(stats))
