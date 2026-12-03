"""Slide 10: one RGB frame with 4 query points, and for each point the map of how similar its DROID feature is to the
features of every pixel (the point's slice of the all-pairs correlation volume, level 0: <f_i(q), f(p)> / sqrt(128)).

Frame i = keyframe 50 of the T-012 office run (teddy-bear frame on the slide). Main set: similarity with keyframe 51
(the next keyframe; this pair is an edge of the SLAM frame graph); the ring marks the true match from TUM ground truth +
Kinect depth. Alternative set: similarity with frame i itself (self-similarity).
Points are fixed by meaning before looking at the maps: monitor corner (snapped to the strongest corner within +-12 px),
teddy-bear head, desk front edge (snapped to the largest gradient within +-12 px), floor.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(r"D:\Robotics\DroidSLAM")
sys.path.insert(0, str(ROOT / "scripts"))
import ppt_slide10_correlation as pc  # noqa: E402  (demo_resize, gt_pose, paths, fnet set-up)
from modules.extractor import BasicEncoder  # noqa: E402

OUT = ROOT / "results" / "ppt_slide10_points"
POINTS = [  # name, approx (x, y) in the 512 x 384 frame, snap rule, colour
    ("monitor_corner", (272, 65), "corner", "#00d0ff"),
    ("teddy_head", (205, 190), None, "#8cff3f"),
    ("desk_edge", (435, 222), "edge", "#4f7dff"),
    ("floor", (125, 300), None, "#ff5ad1"),
]
PANEL_IN, DPI = (2.24, 1.68), 400


def snap(gray, x, y, rule, r=12):
    if rule is None:
        return x, y
    if rule == "corner":
        score = cv2.cornerMinEigenVal(gray, 5)
    else:
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        score = np.hypot(gx, gy)
    win = score[y - r:y + r + 1, x - r:x + r + 1]
    dy, dx = np.unravel_index(int(np.argmax(win)), win.shape)
    return x - r + int(dx), y - r + int(dy)


def ring(ax, x, y, colour, s=230):
    ax.scatter([x], [y], s=s, facecolors="none", edgecolors="black", linewidths=4.2)
    ax.scatter([x], [y], s=s, facecolors="none", edgecolors=colour, linewidths=2.2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import os
    names = sorted(os.listdir(pc.SEQ / "rgb"))
    fed = names[::3]
    rec = torch.load(pc.RECON, map_location="cpu")
    fids = np.rint(rec["tstamps"].numpy().astype(np.float64)).astype(int)
    fi, fj = int(fids[pc.KF_I]), int(fids[pc.KF_I + 1])
    ti, tj = float(Path(fed[fi]).stem), float(Path(fed[fj]).stem)
    img_i, img_j = cv2.imread(str(pc.SEQ / "rgb" / fed[fi])), cv2.imread(str(pc.SEQ / "rgb" / fed[fj]))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fnet = BasicEncoder(output_dim=128, norm_fn="instance").to(dev).eval()
    sd = torch.load(ROOT / "data" / "weights" / "droid.pth", map_location="cpu")
    fnet.load_state_dict({k.replace("module.", "")[5:]: v for k, v in sd.items() if k.replace("module.", "").startswith("fnet.")})
    MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    STDV = torch.as_tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def fmap(img_bgr):
        im = torch.as_tensor(pc.demo_resize(img_bgr)).permute(2, 0, 1)[None]
        x = (im[None, :, [2, 1, 0]].to(dev) / 255.0).sub_(MEAN).div_(STDV)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            f = fnet(x).squeeze(0)
        return f[0].float().cpu().numpy()

    Fi, Fj = fmap(img_i), fmap(img_j)
    C, H, W = Fi.shape

    # true match of each point in frame j (TUM ground truth + Kinect depth), as in ppt_slide10_correlation.py
    gt = np.loadtxt(pc.SEQ / "groundtruth.txt", comments="#")
    Twi, _ = pc.gt_pose(gt, ti)
    Twj, _ = pc.gt_pose(gt, tj)
    drows = [ln.split() for ln in (pc.SEQ / "depth.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    dts = np.array([float(a) for a, _ in drows])
    depth = cv2.imread(str(pc.SEQ / drows[int(np.argmin(np.abs(dts - ti)))][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
    fx, fy, cx, cy = pc.K640
    Tji = np.linalg.inv(Twj) @ Twi

    rgb_i = pc.demo_resize(img_i)[:, :, ::-1]
    gray_i = cv2.cvtColor(pc.demo_resize(img_i), cv2.COLOR_BGR2GRAY)
    gray_j = cv2.cvtColor(pc.demo_resize(img_j), cv2.COLOR_BGR2GRAY)
    EXT = (-0.5, 511.5, 383.5, -0.5)
    info = {"frame_i": fed[fi], "frame_j": fed[fj], "kf": [pc.KF_I, pc.KF_I + 1], "points": []}
    pts = []
    for name, (x0, y0), rule, col in POINTS:
        x, y = snap(gray_i.astype(np.float32), x0, y0, rule)
        u, v = int(round(x / 8)), int(round(y / 8))
        xs, ys = 8 * u / pc.S, 8 * v / pc.S
        d = depth[int(round(ys)), int(round(xs))]
        X = Tji @ np.array([(xs - cx) / fx * d, (ys - cy) / fy * d, d, 1.0])
        tu, tv = (fx * X[0] / X[2] + cx) * pc.S / 8, (fy * X[1] / X[2] + cy) * pc.S / 8
        pts.append((name, u, v, col, (tu, tv) if d > 0 else None))

    for tag, Fo, bg in [("next", Fj, gray_j), ("self", Fi, gray_i)]:
        for name, u, v, col, tm in pts:
            m = (Fi[:, v, u] @ Fo.reshape(C, -1)).reshape(H, W) / np.sqrt(C)
            med = np.median(m)
            z = np.clip((m - med) / (m.max() - med), 0, 1)
            pv, pu = np.unravel_index(int(np.argmax(m)), m.shape)
            fig = plt.figure(figsize=PANEL_IN, dpi=DPI)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(bg, cmap="gray", vmin=0, vmax=650, extent=EXT)
            rgba = plt.get_cmap("inferno")(0.25 + 0.75 * z)
            rgba[..., 3] = z ** 0.7
            ax.imshow(rgba, extent=EXT, interpolation="nearest")
            mark = tm if tag == "next" else (u, v)
            if mark is not None:
                ring(ax, 8 * mark[0] + 3.5, 8 * mark[1] + 3.5, col)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.add_patch(plt.Rectangle((-0.5, -0.5), 512, 384, fill=False, edgecolor=col, linewidth=6))
            ax.set_xlim(EXT[0], EXT[1])
            ax.set_ylim(EXT[2], EXT[3])
            ax.set_axis_off()
            fig.savefig(OUT / f"{tag}_{name}.png", dpi=DPI)
            plt.close(fig)
            if tag == "next":
                info["points"].append({"name": name, "grid_uv": [u, v], "px_xy": [8 * u, 8 * v], "colour": col,
                                       "true_match_grid_uv": None if tm is None else [float(tm[0]), float(tm[1])],
                                       "peak_grid_uv": [int(pu), int(pv)],
                                       "peak_to_true_cells": None if tm is None else float(np.hypot(pu - tm[0], pv - tm[1])),
                                       "share_above_half_peak": float((z > 0.5).mean())})

    # the RGB frame with the 4 points
    fig = plt.figure(figsize=PANEL_IN, dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb_i, extent=EXT)
    for name, u, v, col, _ in pts:
        ring(ax, 8 * u + 3.5, 8 * v + 3.5, col)
    ax.set_axis_off()
    fig.savefig(OUT / "rgb_points.png", dpi=DPI)
    plt.close(fig)

    # composite for the slide: RGB left, 2 x 2 maps right (no text)
    for tag in ["next", "self"]:
        FW, FH = 6.9, 2.72                                  # inches; RGB 3.6 x 2.7 left, 2 x 2 maps 1.56 x 1.17 right
        fig = plt.figure(figsize=(FW, FH), dpi=DPI)
        ax = fig.add_axes([0, 0.01 / FH, 3.6 / FW, 2.7 / FH])
        ax.imshow(plt.imread(OUT / "rgb_points.png"))
        ax.set_axis_off()
        mw, mh, g = 1.56, 1.17, 0.06
        top = (FH - (2 * mh + g)) / 2
        for k, (name, *_rest) in enumerate(pts):
            r, c = divmod(k, 2)
            x0 = (3.6 + 0.12 + c * (mw + g)) / FW
            y0 = (FH - top - (r + 1) * mh - r * g) / FH
            a = fig.add_axes([x0, y0, mw / FW, mh / FH])
            a.imshow(plt.imread(OUT / f"{tag}_{name}.png"))
            a.set_axis_off()
        fig.savefig(OUT / f"composite_{tag}.png", dpi=DPI)
        plt.close(fig)
    # vertical composite: RGB on top (3.4 x 2.55 in), 2 x 2 maps below (1.67 x 1.2525 in each), no text
    for tag in ["next", "self"]:
        FW, mw, g, gap = 3.4, 1.67, 0.06, 0.10
        rh, mh = FW * 0.75, mw * 0.75
        FH = rh + gap + 2 * mh + g
        fig = plt.figure(figsize=(FW, FH), dpi=DPI)
        ax = fig.add_axes([0, (FH - rh) / FH, 1, rh / FH])
        ax.imshow(plt.imread(OUT / "rgb_points.png"))
        ax.set_axis_off()
        for k, (name, *_rest) in enumerate(pts):
            r, c = divmod(k, 2)
            a = fig.add_axes([c * (mw + g) / FW, (2 * mh + g - (r + 1) * mh - r * g) / FH, mw / FW, mh / FH])
            a.imshow(plt.imread(OUT / f"{tag}_{name}.png"))
            a.set_axis_off()
        fig.savefig(OUT / f"composite_{tag}_vertical.png", dpi=DPI)
        plt.close(fig)
    with open(OUT / "points.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    for p in info["points"]:
        print(p["name"], "grid", p["grid_uv"], "peak->true", None if p["peak_to_true_cells"] is None else round(p["peak_to_true_cells"], 1),
              "above-half", round(p["share_above_half_peak"], 4), flush=True)


if __name__ == "__main__":
    main()
