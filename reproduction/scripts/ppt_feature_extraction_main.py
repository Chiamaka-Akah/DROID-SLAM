"""Main figure for the 'Feature extraction and correlation' slide.

frame i (keyframe 50 of the T-012 office run) -> official fnet features (48 x 64 x 128, drawn as a stack of 8 real channels)
-> the feature of one query pixel P is compared with every pixel of frame j (keyframe 51) -> correlation map, average-pooled
into DROID's 4-level pyramid (48x64, 24x32, 12x16, 6x8), drawn as stacked slabs.
P = the 'textured' query of scripts/ppt_slide10_correlation.py (sharpest correlation peak that lands within 1 cell of the
true match); true match from TUM ground truth + Kinect depth. Reuses that script's helpers; nothing is re-trained or tuned.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon, FancyArrowPatch  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ppt_slide10_correlation as base  # noqa: E402  (helpers only; its main() is not run)

ROOT = base.ROOT
SEQ, S, K640 = base.SEQ, base.S, base.K640
OUT = ROOT / "results" / "ppt_feature_extraction"
FIG_W, FIG_H, DPI = 12.1, 4.6, 300
KF_I = 50
N_CH = 8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(os.listdir(SEQ / "rgb"))
    fed = names[::3]
    rec = torch.load(base.RECON, map_location="cpu")
    fids = np.rint(rec["tstamps"].numpy().astype(np.float64)).astype(int)
    fi, fj = int(fids[KF_I]), int(fids[KF_I + 1])
    ti, tj = float(Path(fed[fi]).stem), float(Path(fed[fj]).stem)
    img_i, img_j = cv2.imread(str(SEQ / "rgb" / fed[fi])), cv2.imread(str(SEQ / "rgb" / fed[fj]))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fnet = base.BasicEncoder(output_dim=128, norm_fn="instance").to(dev).eval()
    sd = torch.load(ROOT / "data" / "weights" / "droid.pth", map_location="cpu")
    fnet.load_state_dict({k.replace("module.", "")[5:]: v for k, v in sd.items() if k.replace("module.", "").startswith("fnet.")})
    MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    STDV = torch.as_tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def fmap(img_bgr):
        im = torch.as_tensor(base.demo_resize(img_bgr)).permute(2, 0, 1)[None]
        x = (im[None, :, [2, 1, 0]].to(dev) / 255.0).sub_(MEAN).div_(STDV)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            f = fnet(x).squeeze(0)
        return f[0].float().cpu().numpy()

    Fi, Fj = fmap(img_i), fmap(img_j)
    C, H, W = Fi.shape
    corr = (Fi.reshape(C, -1).T @ Fj.reshape(C, -1)) / np.sqrt(C)

    # true match of every grid cell of frame i (ground truth + Kinect depth), as in ppt_slide10_correlation.py
    gt = np.loadtxt(SEQ / "groundtruth.txt", comments="#")
    Twi, _ = base.gt_pose(gt, ti)
    Twj, _ = base.gt_pose(gt, tj)
    drows = [ln.split() for ln in (SEQ / "depth.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    dts = np.array([float(a) for a, _ in drows])
    depth = cv2.imread(str(SEQ / drows[int(np.argmin(np.abs(dts - ti)))][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
    fx, fy, cx, cy = K640
    Tji = np.linalg.inv(Twj) @ Twi
    vv, uu = np.mgrid[0:H, 0:W]
    x640, y640 = 8 * uu / S, 8 * vv / S
    d = depth[np.clip(np.rint(y640).astype(int), 0, 479), np.clip(np.rint(x640).astype(int), 0, 639)]
    X = np.stack([(x640 - cx) / fx * d, (y640 - cy) / fy * d, d, np.ones_like(d)], -1) @ Tji.T
    uj = (fx * X[..., 0] / X[..., 2] + cx) * S / 8
    vj = (fy * X[..., 1] / X[..., 2] + cy) * S / 8
    valid = (d > 0) & (X[..., 2] > 0) & (uj >= 0) & (uj <= W - 1) & (vj >= 0) & (vj <= H - 1)

    # query P: the 'textured' rule of ppt_slide10_correlation.py
    med = np.median(corr, axis=1)
    am = corr.argmax(1)
    pv, pu = am // W, am % W
    dist_gt = np.hypot(pu - uj.ravel(), pv - vj.ravel())
    yy, xx = np.mgrid[0:H, 0:W]
    sharp = np.zeros(H * W)
    for q in np.flatnonzero(valid.ravel()):
        far = np.hypot(xx - pu[q], yy - pv[q]).ravel() > 2
        sharp[q] = (corr[q, am[q]] - med[q]) / max(corr[q, far].max() - med[q], 1e-9)
    M = 6                                                       # display rule: P and its match >= 6 cells from the border
    inner = ((yy >= M) & (yy < H - M) & (xx >= M) & (xx < W - M)).ravel()
    inner &= ((uj >= M) & (uj <= W - 1 - M) & (vj >= M) & (vj <= H - 1 - M)).ravel()
    cand = np.flatnonzero(valid.ravel() & inner & (dist_gt <= 1.0))
    q = int(cand[np.argmax(sharp[cand])])
    qv, qu = divmod(q, W)
    mu, mv = float(uj[qv, qu]), float(vj[qv, qu])

    # DROID CorrBlock pyramid: avg_pool2d(kernel 2, stride 2) three times on the [H, W] correlation map of P
    c0 = torch.as_tensor(corr[q].reshape(1, 1, H, W), dtype=torch.float32)
    pyr = [c0]
    for _ in range(3):
        pyr.append(F.avg_pool2d(pyr[-1], 2, stride=2))
    pyr = [p[0, 0].numpy() for p in pyr]

    # ---------------------------------------------------------------- figure (one axis in inches)
    plt.rcParams.update({"font.family": "Arial", "font.size": 12})
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    labels = []

    def text(x, y, s, **kw):
        labels.append(s)
        ax.text(x, y, s, **kw)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=1.8, color="0.25", zorder=50))

    # 1) frame i with P
    rgb_i = base.demo_resize(img_i)[:, :, ::-1]
    x0, w0 = 0.15, 2.6
    h0 = w0 * 384 / 512
    y0 = 2.35 - h0 / 2
    ax.imshow(rgb_i, extent=[x0, x0 + w0, y0, y0 + h0], zorder=2)
    px, py = x0 + (qu + 0.5) * 8 / 512 * w0, y0 + h0 - (qv + 0.5) * 8 / 384 * h0
    ax.add_patch(plt.Circle((px, py), 0.09, fill=False, ec="red", lw=2.2, zorder=5))
    text(px + 0.12, py + 0.1, "P", color="red", fontsize=14, fontweight="bold", va="bottom", zorder=6)
    text(x0 + w0 / 2, y0 - 0.12, "frame i", ha="center", va="top")

    # 2) feature stack: 8 real channels, offset like channels_stack.png
    fs_x, fs_w = 3.35, 2.15
    fs_h = fs_w * H / W
    dx = dy = 0.1
    fs_y = 2.35 - (fs_h + (N_CH - 1) * dy) / 2
    for k in range(N_CH - 1, -1, -1):
        ch = Fi[k]
        lo, hi = np.percentile(ch, [2, 98])
        xk, yk = fs_x + k * dx, fs_y + k * dy
        z = 10 + 2 * (N_CH - k)
        ax.add_patch(plt.Rectangle((xk - 0.02, yk - 0.02), fs_w + 0.04, fs_h + 0.04, fc="white", ec="none", zorder=z))
        ax.imshow(ch, cmap="viridis", vmin=lo, vmax=hi, extent=[xk, xk + fs_w, yk, yk + fs_h], interpolation="nearest", zorder=z + 1)
    cu, cvv = (qu + 0.5) / W * fs_w, fs_h - (qv + 0.5) / H * fs_h
    ax.add_patch(plt.Rectangle((fs_x + cu - 0.05, fs_y + cvv - 0.05), 0.10, 0.10, fill=False, ec="red", lw=2, zorder=41))
    fs_right = fs_x + (N_CH - 1) * dx + fs_w
    text((fs_x + fs_right) / 2, fs_y - 0.12, "features of frame i", ha="center", va="top")
    text((fs_x + fs_right) / 2, fs_y - 0.42, "48 x 64 x 128 (1/8 res), 8 channels shown", ha="center", va="top", fontsize=11, color="0.35")
    arrow(x0 + w0 + 0.08, 2.35, fs_x - 0.08, 2.35)
    text((x0 + w0 + fs_x) / 2, 2.47, "CNN", ha="center", va="bottom")

    # 3) frame j with the true match (top right)
    rgb_j = base.demo_resize(img_j)[:, :, ::-1]
    jx, jw = 7.1, 1.75
    jh = jw * 384 / 512
    jy = 4.25 - jh
    ax.imshow(rgb_j, extent=[jx, jx + jw, jy, jy + jh], zorder=2)
    mx, my = jx + (mu + 0.5) / W * jw, jy + jh - (mv + 0.5) / H * jh
    ax.add_patch(plt.Circle((mx, my), 0.08, fill=False, ec="white", lw=2.2, zorder=5))
    text(jx + jw + 0.1, jy + jh / 2, "frame j", ha="left", va="center")
    arrow(fs_right + 0.1, 2.35 + 0.3, jx - 0.1, jy + jh / 2)
    text((fs_right + jx) / 2 - 0.1, jy + jh / 2 + 0.05, "P's feature x\nevery pixel of j", ha="center", va="bottom", fontsize=11, color="0.25")

    # 4) correlation pyramid of P: 4 sheared slabs, largest at the bottom, right-aligned
    base_w, gap, sy, sk = 2.5, 0.2, 0.42, np.tan(np.deg2rad(35))
    right, cy = 11.95, 0.45
    names_lv = ["1/8    48 x 64", "1/16   24 x 32", "1/32   12 x 16", "1/64    6 x 8"]
    centre = None
    for lvl, m in enumerate(pyr):
        w = base_w / (2 ** lvl)
        h = w * H / W
        ext = w + sk * h * sy
        left = right - (base_w + sk * base_w * H / W * sy) / 2 - ext / 2
        tr = Affine2D().scale(1.0, sy).skew(np.deg2rad(35), 0).translate(left, cy) + ax.transData
        lo, hi = np.percentile(m, [1, 99.8])
        im = ax.imshow(m, cmap="magma", vmin=lo, vmax=hi, extent=[0, w, 0, h], interpolation="nearest", zorder=20 + lvl)
        im.set_transform(tr)
        border = Polygon([[0, 0], [w, 0], [w, h], [0, h]], closed=True, fill=False, ec="0.3", lw=0.8, zorder=21 + lvl)
        border.set_transform(tr)
        ax.add_patch(border)
        hl, wl = m.shape
        mxl, myl = (mu / 2 ** lvl + 0.5) / wl * w, h - (mv / 2 ** lvl + 0.5) / hl * h
        mk, = ax.plot([mxl], [myl], marker="o", ms=8 - lvl, mfc="none", mec="white", mew=1.8, zorder=30 + lvl)
        mk.set_transform(tr)
        if centre is None:
            centre = left + ext / 2
        text(left - 0.12, cy + h * sy / 2, names_lv[lvl], ha="right", va="center", fontsize=11)
        cy = cy + h * sy + gap
    text(centre, 0.32, "correlation pyramid of P", ha="center", va="top")
    arrow(jx + jw / 2, jy - 0.08, centre - 0.2, cy - gap + 0.1)
    text(0.15, 0.12, "red = query pixel P in frame i;  white circle = its true match in frame j (Kinect depth + ground-truth pose)",
         ha="left", va="bottom", fontsize=11, color="0.35")
    p = OUT / "feature_extraction_main.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    side = {"frame_i": {"kf": KF_I, "fid": fi, "file": fed[fi]}, "frame_j": {"kf": KF_I + 1, "fid": fj, "file": fed[fj]},
            "query_grid_uv": [qu, qv], "true_match_grid_uv": [mu, mv], "peak_grid_uv": [int(pu[q]), int(pv[q])],
            "peak_to_true_cells": float(dist_gt[q]), "channels_shown": list(range(N_CH)),
            "pyramid_shapes": [list(m.shape) for m in pyr], "figsize_in": [FIG_W, FIG_H], "dpi": DPI, "labels": labels,
            "query_rule": "textured rule of ppt_slide10_correlation.py, with P and its true match >= 6 cells from the border", "note": "Features: official fnet / droid.pth; "
                    "pyramid: avg_pool2d(2) x3 as in DROID's CorrBlock."}
    (OUT / "feature_extraction_main.json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(json.dumps({k: side[k] for k in ("query_grid_uv", "true_match_grid_uv", "peak_grid_uv", "peak_to_true_cells", "pyramid_shapes")}))


if __name__ == "__main__":
    main()
