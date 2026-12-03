"""Slide 10 (Feature extraction and correlation): feature-saliency maps for the office frames shown on the slide.

saliency = L2 norm of the 128-d fnet feature at every 1/8-resolution pixel. The correlation volume is the dot product
of these features / sqrt(128), so a pixel with a large feature norm gives strong correlation responses.
The feature map is computed exactly as droid_slam/motion_filter.py does in the SLAM run: demo.py resize to 384x512,
BGR -> RGB, /255, ImageNet mean/std, fp16 autocast, official droid.pth (fnet weights only). As a check, the map of
fid 0 is compared with the one the read-only recorder saved during the T-015 run (probe/dense/feat_000000.npz).

usage: python scripts/ppt_slide10_saliency.py <slide screenshot png>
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
PROBE_FEAT0 = ROOT / "results" / "T-015" / "rgbd_dataset_freiburg3_long_office_household_r0" / "probe" / "dense" / "feat_000000.npz"
OUT = ROOT / "results" / "ppt_slide10_saliency"
# left-column image boxes measured on the 1280x720 slide screenshot (x0, y0, x1, y1)
BOXES = [(170, 128, 384, 289), (170, 305, 384, 466), (170, 470, 384, 628)]
PANEL_IN = (2.24, 1.68)   # 4:3, size of the right-column pictures on the slide
DPI = 400
CMAP = "inferno"


def gray_sig(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (64, 48), interpolation=cv2.INTER_AREA)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-9)


def demo_resize(img):
    """demo.py image_stream: resize to ~384x512 area, crop to a multiple of 8 (tum3.txt has no distortion)."""
    h0, w0 = img.shape[:2]
    h1 = int(h0 * np.sqrt((384 * 512) / (h0 * w0)))
    w1 = int(w0 * np.sqrt((384 * 512) / (h0 * w0)))
    img = cv2.resize(img, (w1, h1))
    return img[:h1 - h1 % 8, :w1 - w1 % 8]


def main():
    shot = cv2.imread(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(os.listdir(SEQ / "rgb"))
    sy, sx = shot.shape[0] / 720, shot.shape[1] / 1280
    crops = [gray_sig(shot[int(y0 * sy) + 3:int(y1 * sy) - 3, int(x0 * sx) + 3:int(x1 * sx) - 3]) for x0, y0, x1, y1 in BOXES]

    # 1) which images are on the slide: best normalised correlation over all 2585 images
    sigs = np.stack([gray_sig(cv2.imread(str(SEQ / "rgb" / n), cv2.IMREAD_REDUCED_COLOR_4)) for n in names])
    frames = []
    for k, cr in enumerate(crops):
        sc = sigs.reshape(len(names), -1) @ cr.ravel()
        i = int(np.argmax(sc))
        frames.append({"row": k, "image_index": i, "file": names[i], "match_score": float(sc[i]),
                       "fid": (i // 3) if i % 3 == 0 else None})
        print(f"row {k}: {names[i]} (index {i}, fid {frames[-1]['fid']}), score {sc[i]:.4f}", flush=True)

    # 2) fnet exactly as motion_filter.py
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fnet = BasicEncoder(output_dim=128, norm_fn="instance").to(dev).eval()
    sd = torch.load(ROOT / "data" / "weights" / "droid.pth", map_location="cpu")
    sd = {k.replace("module.", "")[len("fnet."):]: v for k, v in sd.items() if k.replace("module.", "").startswith("fnet.")}
    fnet.load_state_dict(sd)
    MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    STDV = torch.as_tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    @torch.no_grad()
    def fmap(img_bgr):
        im = torch.as_tensor(demo_resize(img_bgr)).permute(2, 0, 1)[None]          # [1,3,H,W] uint8 BGR (demo)
        x = im[None, :, [2, 1, 0]].to(dev) / 255.0                                  # motion_filter.track
        x = x.sub_(MEAN).div_(STDV)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            f = fnet(x).squeeze(0)                                                  # [1,128,48,64]
        return f[0].float().cpu().numpy()

    check = {}
    if PROBE_FEAT0.exists():
        ref = np.load(PROBE_FEAT0)["fmap"].astype(np.float32)
        got = fmap(cv2.imread(str(SEQ / "rgb" / names[0])))
        check = {"probe_feat": str(PROBE_FEAT0.relative_to(ROOT)).replace("\\", "/"),
                 "max_abs_diff": float(np.abs(got - ref).max()), "ref_abs_max": float(np.abs(ref).max()),
                 "norm_rel_diff_max": float((np.abs(np.linalg.norm(got, axis=0) - np.linalg.norm(ref, axis=0))
                                             / np.linalg.norm(ref, axis=0)).max())}
        print("check vs probe fid 0:", check, flush=True)

    # 3) three candidate maps per frame
    imgs = [demo_resize(cv2.imread(str(SEQ / "rgb" / f["file"]))) for f in frames]
    feats = [fmap(cv2.imread(str(SEQ / "rgb" / f["file"]))) for f in frames]           # [128,48,64] each

    def distinct(F, r=3):
        """1 - max cosine similarity to the other features in the (2r+1)^2 window (DROID level-0 lookup, r = 3)."""
        Fn = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)
        C, H, W = Fn.shape
        P = np.pad(Fn, ((0, 0), (r, r), (r, r)), mode="edge")
        best = np.full((H, W), -1.0, np.float32)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy == 0 and dx == 0:
                    continue
                sim = (Fn * P[:, r + dy:r + dy + H, r + dx:r + dx + W]).sum(0)
                best = np.maximum(best, sim)
        return 1.0 - best

    maps = {"norm": [np.linalg.norm(F, axis=0) for F in feats], "distinct": [distinct(F) for F in feats]}
    X = np.concatenate([F.reshape(128, -1).T for F in feats])                          # joint PCA over the 3 frames
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:3].T
    lo, hi = np.percentile(Z, 2, axis=0), np.percentile(Z, 98, axis=0)
    Z = np.clip((Z - lo) / (hi - lo), 0, 1)
    n = 48 * 64
    maps["pca"] = [Z[k * n:(k + 1) * n].reshape(48, 64, 3) for k in range(len(feats))]

    def grad_saliency(img_bgr):
        """Input-gradient saliency (Simonyan et al. 2014): |d sum_p ||f(p)||^2 / d input|, max over RGB, full resolution."""
        im = torch.as_tensor(demo_resize(img_bgr)).permute(2, 0, 1)[None]
        x = ((im[None, :, [2, 1, 0]].to(dev) / 255.0) - MEAN) / STDV
        x = x.detach().requires_grad_(True)
        f = fnet(x)                                                                     # fp32 for a clean gradient
        (f.float() ** 2).sum().backward()
        return x.grad[0, 0].abs().amax(0).cpu().numpy()                                 # [384,512]

    maps["grad"] = [grad_saliency(cv2.imread(str(SEQ / "rgb" / f["file"]))) for f in frames]

    side = {"frames": frames, "check_vs_probe": check, "panel_in": PANEL_IN, "dpi": DPI, "variants": {}}
    for name, ms in maps.items():
        if name == "pca":
            kw = {}
            side["variants"][name] = {"what": "first 3 principal components of the 128-d fnet feature (joint over the 3 frames) -> RGB, 2-98 % stretch"}
        else:
            vmin, vmax = np.percentile(np.concatenate([m.ravel() for m in ms]), [2, 98] if name != "grad" else [1, 99])
            kw = {"cmap": CMAP, "vmin": vmin, "vmax": vmax}
            side["variants"][name] = {"what": {"norm": "L2 norm of the 128-d fnet feature",
                                               "grad": "input-gradient saliency |d sum ||f||^2 / d image|, max over RGB, 384 x 512",
                                               "distinct": "1 - max cosine similarity to the features in the 7x7 window (correlation lookup radius 3)"}[name],
                                      "colormap": CMAP, "vmin": float(vmin), "vmax": float(vmax)}
        for f, m in zip(frames, ms):
            fig = plt.figure(figsize=PANEL_IN, dpi=DPI)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(m, interpolation="nearest", aspect="auto", **kw)
            ax.set_axis_off()
            fig.savefig(OUT / f"{name}_row{f['row'] + 1}.png", dpi=DPI)
            plt.close(fig)
        # preview sheet (input | map) for checking only, not for the slide
        fig, axs = plt.subplots(3, 2, figsize=(4.8, 5.4), dpi=150, gridspec_kw={"wspace": 0.04, "hspace": 0.06})
        for r, (im, m) in enumerate(zip(imgs, ms)):
            axs[r, 0].imshow(im[:, :, ::-1])
            axs[r, 1].imshow(m, interpolation="nearest", aspect="auto", **kw)
            for a in axs[r]:
                a.set_axis_off()
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        fig.savefig(OUT / f"preview_{name}.png")
        plt.close(fig)
    with open(OUT / "saliency.json", "w", encoding="utf-8") as fh:
        json.dump(side, fh, indent=1)
    print("done ->", OUT, flush=True)


if __name__ == "__main__":
    main()
