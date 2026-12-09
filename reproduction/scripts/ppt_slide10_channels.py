"""Slide 10: the feature matrix itself. fnet turns the 384 x 512 frame into a 128 x 48 x 64 tensor; each of the 128
channels is a 48 x 64 map. Frame = keyframe 50 of the T-012 office run (teddy-bear frame on the slide).
Channels shown: 0-15 in order (no picking). Each channel scaled to its own 2-98 % range, nearest upsampling (1/8 grid).
Outputs (no text): channels_grid_vertical.png (RGB on top, 4 x 4 channels below), channels_stack.png (8 real channel maps
stacked like the slices of the tensor).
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
sys.path.insert(0, str(ROOT / "scripts"))
import ppt_slide10_correlation as pc  # noqa: E402
from modules.extractor import BasicEncoder  # noqa: E402

OUT = ROOT / "results" / "ppt_slide10_channels"
DPI = 400
CMAP = "viridis"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fed = sorted(os.listdir(pc.SEQ / "rgb"))[::3]
    rec = torch.load(pc.RECON, map_location="cpu")
    fi = int(np.rint(float(rec["tstamps"][pc.KF_I])))
    img = cv2.imread(str(pc.SEQ / "rgb" / fed[fi]))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fnet = BasicEncoder(output_dim=128, norm_fn="instance").to(dev).eval()
    sd = torch.load(ROOT / "data" / "weights" / "droid.pth", map_location="cpu")
    fnet.load_state_dict({k.replace("module.", "")[5:]: v for k, v in sd.items() if k.replace("module.", "").startswith("fnet.")})
    MEAN = torch.as_tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    STDV = torch.as_tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    with torch.no_grad():
        im = torch.as_tensor(pc.demo_resize(img)).permute(2, 0, 1)[None]
        x = (im[None, :, [2, 1, 0]].to(dev) / 255.0).sub_(MEAN).div_(STDV)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            F = fnet(x).squeeze(0)[0].float().cpu().numpy()          # [128, 48, 64]
    rgb = pc.demo_resize(img)[:, :, ::-1]

    def norm(c):
        lo, hi = np.percentile(F[c], [2, 98])
        return np.clip((F[c] - lo) / (hi - lo + 1e-9), 0, 1)

    # 1) RGB on top, channels 0-15 as a 4 x 4 grid below
    FW, g = 3.4, 0.04
    tw = (FW - 3 * g) / 4
    th = tw * 0.75
    rh = FW * 0.75
    gap = 0.10
    FH = rh + gap + 4 * th + 3 * g
    fig = plt.figure(figsize=(FW, FH), dpi=DPI)
    ax = fig.add_axes([0, (FH - rh) / FH, 1, rh / FH])
    ax.imshow(rgb)
    ax.set_axis_off()
    for k in range(16):
        r, c = divmod(k, 4)
        a = fig.add_axes([c * (tw + g) / FW, (4 * th + 3 * g - (r + 1) * th - r * g) / FH, tw / FW, th / FH])
        a.imshow(norm(k), cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        a.set_axis_off()
    fig.savefig(OUT / "channels_grid_vertical.png", dpi=DPI)
    plt.close(fig)

    # 2) stack of 8 real channel maps (channel 0 in front), drawn back to front with a diagonal offset
    n, sw = 8, 2.4                                 # slices, slice width (in)
    sh = sw * 0.75
    dx, dy = 0.11, 0.09
    SW, SH = sw + (n - 1) * dx + 0.04, sh + (n - 1) * dy + 0.04
    fig = plt.figure(figsize=(SW, SH), dpi=DPI)
    for k in reversed(range(n)):
        a = fig.add_axes([(0.02 + k * dx) / SW, (0.02 + k * dy) / SH, sw / SW, sh / SH])
        a.imshow(norm(k), cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        for s in a.spines.values():
            s.set_edgecolor("white")
            s.set_linewidth(1.5)
        a.set_xticks([])
        a.set_yticks([])
    fig.savefig(OUT / "channels_stack.png", dpi=DPI)
    plt.close(fig)

    info = {"frame": fed[fi], "kf": pc.KF_I, "tensor_shape": list(F.shape), "channels_grid": list(range(16)),
            "channels_stack_front_to_back": list(range(n)), "scaling": "each channel 2-98 % of its own values",
            "channel_std": [float(F[c].std()) for c in range(16)]}
    with open(OUT / "channels.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    print("tensor", F.shape, "->", OUT, flush=True)


if __name__ == "__main__":
    main()
