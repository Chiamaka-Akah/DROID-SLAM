"""Slide 10 (Feature extraction and correlation): correlation response of two query pixels.

Frame i = keyframe 50 of the T-012 office run (fid 412, the teddy-bear frame on the slide), frame j = keyframe 51.
Features: official fnet (droid.pth), preprocessing exactly as motion_filter.py (checked against the T-015 probe export
in scripts/ppt_slide10_saliency.py: max diff 0.0). Correlation: level 0 of DROID's CorrBlock, <f_i(q), f_j(p)> / sqrt(128)
for every pixel p of frame j (all pairs, 48 x 64 grid).
True match: independent of DROID -- TUM ground-truth poses + Kinect depth of frame i, projected into frame j.
Query points (fixed rules, no hand picking):
  textured: among pixels whose correlation peak lands within 1 cell of the true match, the sharpest peak
  blank   : among bright pixels (mean grey > 150 in the 8x8 block) with a true match, the weakest texture (block std)
sharpness = (c_max - c_median) / (c_2nd - c_median), c_2nd = max outside 2 cells of the peak.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
sys.path.insert(0, str(DROID / "droid_slam"))
from modules.extractor import BasicEncoder  # noqa: E402

SEQ = ROOT / "data" / "tum" / "rgbd_dataset_freiburg3_long_office_household"
RECON = ROOT / "results" / "T-012" / "rgbd_dataset_freiburg3_long_office_household_r0" / "reconstruction.pth"
OUT = ROOT / "results" / "ppt_slide10_correlation"
K640 = np.loadtxt(DROID / "calib" / "tum3.txt")[:4]          # fx fy cx cy for 640 x 480
S = 0.8                                                       # demo.py resize 480x640 -> 384x512
PANEL_IN, DPI = (2.24, 1.68), 400
KF_I = 50


def demo_resize(img):
    h0, w0 = img.shape[:2]
    h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
    w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
    img = cv2.resize(img, (w1, h1))
    return img[:h1 - h1 % 8, :w1 - w1 % 8]


def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gt_pose(gt, t):
    k = int(np.argmin(np.abs(gt[:, 0] - t)))
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_R(gt[k, 4:8])
    T[:3, 3] = gt[k, 1:4]
    return T, abs(gt[k, 0] - t)                                # T_wc of the colour camera (TUM convention)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(os.listdir(SEQ / "rgb"))
    fed = names[::3]
    rec = torch.load(RECON, map_location="cpu")
    fids = np.rint(rec["tstamps"].numpy().astype(np.float64)).astype(int)
    fi, fj = int(fids[KF_I]), int(fids[KF_I + 1])
    ti, tj = float(Path(fed[fi]).stem), float(Path(fed[fj]).stem)
    img_i = cv2.imread(str(SEQ / "rgb" / fed[fi]))
    img_j = cv2.imread(str(SEQ / "rgb" / fed[fj]))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fnet = BasicEncoder(output_dim=128, norm_fn="instance").to(dev).eval()
    sd = torch.load(ROOT / "data" / "weights" / "droid.pth", map_location="cpu")
    fnet.load_state_dict({k.replace("module.", "")[5:]: v for k, v in sd.items() if k.replace("module.", "").startswith("fnet.")})
    MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    STDV = torch.as_tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def fmap(img_bgr):
        im = torch.as_tensor(demo_resize(img_bgr)).permute(2, 0, 1)[None]
        x = (im[None, :, [2, 1, 0]].to(dev) / 255.0).sub_(MEAN).div_(STDV)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            f = fnet(x).squeeze(0)
        return f[0].float().cpu().numpy()                      # [128,48,64]

    Fi, Fj = fmap(img_i), fmap(img_j)
    C, H, W = Fi.shape
    corr = (Fi.reshape(C, -1).T @ Fj.reshape(C, -1)) / np.sqrt(C)   # all pairs [H*W, H*W], DROID CorrBlock level 0

    # true match from TUM ground truth + Kinect depth (independent of DROID)
    gt = np.loadtxt(SEQ / "groundtruth.txt", comments="#")
    Twi, dti = gt_pose(gt, ti)
    Twj, dtj = gt_pose(gt, tj)
    drows = [ln.split() for ln in (SEQ / "depth.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    dts = np.array([float(a) for a, _ in drows])
    kd = int(np.argmin(np.abs(dts - ti)))
    depth = cv2.imread(str(SEQ / drows[kd][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
    fx, fy, cx, cy = K640
    Tji = np.linalg.inv(Twj) @ Twi
    vv, uu = np.mgrid[0:H, 0:W]
    x640, y640 = 8 * uu / S, 8 * vv / S                        # 1/8 grid -> 384x512 -> 640x480
    d = depth[np.clip(np.rint(y640).astype(int), 0, 479), np.clip(np.rint(x640).astype(int), 0, 639)]
    X = np.stack([(x640 - cx) / fx * d, (y640 - cy) / fy * d, d, np.ones_like(d)], -1) @ Tji.T
    uj = (fx * X[..., 0] / X[..., 2] + cx) * S / 8
    vj = (fy * X[..., 1] / X[..., 2] + cy) * S / 8
    valid = (d > 0) & (X[..., 2] > 0) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)

    med = np.median(corr, axis=1)
    am = corr.argmax(1)
    pv, pu = am // W, am % W
    dist_gt = np.hypot(pu - uj.ravel(), pv - vj.ravel())
    yy, xx = np.mgrid[0:H, 0:W]
    sharp = np.zeros(H * W)
    for q in np.flatnonzero(valid.ravel()):
        far = np.hypot(xx - pu[q], yy - pv[q]).ravel() > 2
        sharp[q] = (corr[q, am[q]] - med[q]) / max(corr[q, far].max() - med[q], 1e-9)

    gi = cv2.cvtColor(demo_resize(img_i), cv2.COLOR_BGR2GRAY).astype(np.float32)
    blk_mean = gi.reshape(H, 8, W, 8).mean((1, 3)).ravel()
    blk_std = gi.reshape(H, 8, W, 8).std((1, 3)).ravel()
    inner = ((yy >= 2) & (yy < H - 2) & (xx >= 2) & (xx < W - 2)).ravel()
    inner &= ((uj >= 3) & (uj <= W - 4) & (vj >= 3) & (vj <= H - 4)).ravel()   # true match >= 3 cells from the edge of frame j
    cand_t = np.flatnonzero(valid.ravel() & inner & (dist_gt <= 1.0))
    q_tex = int(cand_t[np.argmax(sharp[cand_t])])
    # flatness over the 3x3-block neighbourhood (24 x 24 px), so the blank point sits inside a large uniform area
    pad = np.pad(gi, 8, mode="edge")
    nb_std = np.array([[pad[8 * v:8 * v + 24, 8 * u:8 * u + 24].std() for u in range(W)] for v in range(H)]).ravel()
    cand_b = np.flatnonzero(valid.ravel() & inner & (blk_mean > 150) & (blk_mean < 245))
    q_blank = int(cand_b[np.argmin(nb_std[cand_b])])

    disp_i, disp_j = demo_resize(img_i)[:, :, ::-1], demo_resize(img_j)
    gray_j = cv2.cvtColor(disp_j, cv2.COLOR_BGR2GRAY)
    rec_out = {"frame_i": {"kf": KF_I, "fid": fi, "file": fed[fi]}, "frame_j": {"kf": KF_I + 1, "fid": fj, "file": fed[fj]},
               "gt_dt_s": [dti, dtj], "kinect_dt_s": float(abs(dts[kd] - ti)),
               "n_valid_query": int(valid.sum()), "share_peak_within_1cell_of_gt": float((dist_gt[valid.ravel()] <= 1).mean()),
               "median_sharpness_valid": float(np.median(sharp[valid.ravel()])), "queries": {}}
    for name, q in [("textured", q_tex), ("blank", q_blank)]:
        qv, qu = divmod(q, W)
        m = corr[q].reshape(H, W)
        z = np.clip((m - med[q]) / (m.max() - med[q]), 0, 1)       # each map scaled to its own peak
        rec_out["queries"][name] = {"grid_uv": [int(qu), int(qv)], "px_uv_384x512": [int(8 * qu), int(8 * qv)],
                                    "true_match_grid_uv": [float(uj[qv, qu]), float(vj[qv, qu])],
                                    "peak_grid_uv": [int(pu[q]), int(pv[q])], "peak_to_true_cells": float(dist_gt[q]),
                                    "sharpness": float(sharp[q]), "share_above_half_peak": float((z > 0.5).mean()),
                                    "block_mean_grey": float(blk_mean[q]), "block_std_grey": float(blk_std[q]),
                                    "neighbourhood_std_grey_24px": float(nb_std[q])}
        # left: frame i with the query point
        fig = plt.figure(figsize=PANEL_IN, dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(disp_i, extent=(-0.5, 511.5, 383.5, -0.5))
        ax.scatter([8 * qu + 3.5], [8 * qv + 3.5], s=260, facecolors="none", edgecolors="black", linewidths=4.0)
        ax.scatter([8 * qu + 3.5], [8 * qv + 3.5], s=260, facecolors="none", edgecolors="white", linewidths=2.0)
        ax.set_axis_off()
        fig.savefig(OUT / f"{name}_query_frame_i.png", dpi=DPI)
        plt.close(fig)
        # right: frame j (grey) + correlation response; ring = true match from ground truth + Kinect
        fig = plt.figure(figsize=PANEL_IN, dpi=DPI)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(gray_j, cmap="gray", vmin=0, vmax=650, extent=(-0.5, 511.5, 383.5, -0.5))
        rgba = plt.get_cmap("inferno")(0.25 + 0.75 * z)
        rgba[..., 3] = np.clip(z, 0, 1) ** 0.7
        ax.imshow(rgba, extent=(-0.5, 511.5, 383.5, -0.5), interpolation="nearest")
        tu, tv = 8 * uj[qv, qu] + 3.5, 8 * vj[qv, qu] + 3.5
        ax.scatter([tu], [tv], s=260, facecolors="none", edgecolors="black", linewidths=4.0)
        ax.scatter([tu], [tv], s=260, facecolors="none", edgecolors="#33d17a", linewidths=2.0)
        ax.set_xlim(-0.5, 511.5)
        ax.set_ylim(383.5, -0.5)
        ax.set_axis_off()
        fig.savefig(OUT / f"{name}_correlation_frame_j.png", dpi=DPI)
        plt.close(fig)

    # preview (2 x 2) for checking only
    fig, axs = plt.subplots(2, 2, figsize=(4.8, 3.7), dpi=150, gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for r, name in enumerate(["textured", "blank"]):
        for c, part in enumerate(["query_frame_i", "correlation_frame_j"]):
            axs[r, c].imshow(plt.imread(OUT / f"{name}_{part}.png"))
            axs[r, c].set_axis_off()
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT / "preview.png")
    plt.close(fig)
    with open(OUT / "correlation.json", "w", encoding="utf-8") as fh:
        json.dump(rec_out, fh, indent=1)
    print(json.dumps(rec_out["queries"], indent=1), "\nvalid", rec_out["n_valid_query"],
          "peak within 1 cell of GT:", round(rec_out["share_peak_within_1cell_of_gt"], 3), flush=True)


if __name__ == "__main__":
    main()
