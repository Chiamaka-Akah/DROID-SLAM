"""T-013: re-plot the two T-012 slide-14 figures at their final slide size (400 dpi) with slide-readable fonts.
Inputs are the existing T-012 results (read-only); no SLAM re-run, no GPU. Writes only under research/tickets/T-013/."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # gpu: none

import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
from matplotlib.ticker import MultipleLocator   # noqa: E402

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-013"
SEQ = "rgbd_dataset_freiburg3_long_office_household"
SEQDIR = ROOT / "data" / "tum" / SEQ
RD = ROOT / "results" / "T-012" / f"{SEQ}_r0"
T012 = ROOT / "research" / "tickets" / "T-012"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
DPI = 400
F1_IN = (4.48, 1.79)
F2_IN = (4.48, 1.65)
TICK_PT, LEGEND_PT = 11, 12
GT_LW, EST_LW = 2.0, 1.5
GAP_IN = 0.08

plt.rcParams["axes.unicode_minus"] = False       # keep all on-figure text ASCII


def aligned_positions():
    """Same evo path as scripts/T-012_eval.py ate(), but writes nothing."""
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    ref = file_interface.read_tum_trajectory_file(str(SEQDIR / "groundtruth.txt"))
    est = file_interface.read_tum_trajectory_file(str(RD / "traj_est.tum"))
    ref, est = sync.associate_trajectories(ref, est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    est_al = copy.deepcopy(est)
    est_al.align(ref, correct_scale=True)
    return float(res.stats["rmse"]), ref.positions_xyz, est_al.positions_xyz


def fig_traj(gt, est):
    mu = gt.mean(0)
    _, _, vt = np.linalg.svd(gt - mu, full_matrices=False)
    P = vt[:2].T                                  # first two principal directions of the GT positions (as T-012)
    g2, e2 = (gt - mu) @ P, (est - mu) @ P
    both = np.vstack([g2, e2])
    pad = 0.12
    xlim = (both[:, 0].min() - pad, both[:, 0].max() + pad)
    ylim = (both[:, 1].min() - pad, both[:, 1].max() + pad)

    W, H = F1_IN
    bottom, top = 0.17, 0.97                      # figure fractions; plot height 0.80 of the figure
    h_in = (top - bottom) * H
    w_in = h_in * (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
    fig = plt.figure(figsize=F1_IN, dpi=DPI)
    ax = fig.add_axes([0.2, bottom, w_in / W, top - bottom])
    ax.plot(g2[:, 0], g2[:, 1], color="0.25", lw=GT_LW, label="Ground truth", solid_capstyle="round")
    ax.plot(e2[:, 0], e2[:, 1], color="tab:orange", lw=EST_LW, label="DROID-SLAM", solid_capstyle="round")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.tick_params(labelsize=TICK_PT, length=3, pad=2)
    ax.set_xlabel("m", fontsize=TICK_PT)
    leg = ax.legend(loc="center left", bbox_to_anchor=(1.06, 0.5), frameon=False, fontsize=LEGEND_PT,
                    handlelength=1.6, borderaxespad=0.0)
    # "m" written once, at the right end of the x tick-label row (saves a text row below the ticks)
    ax.xaxis.set_label_coords(1.0, 0.0)
    ax.xaxis.label.set_horizontalalignment("left")

    def place_label(r):
        tl = [t for t in ax.get_xticklabels() if t.get_text() and t.get_visible()]
        bb = tl[0].get_window_extent(r)
        y_axes = ax.transAxes.inverted().transform((0, (bb.y0 + bb.y1) / 2))[1]
        ax.xaxis.set_label_coords(1.0 + 0.04, y_axes)
        ax.xaxis.label.set_verticalalignment("center")

    # centre the group (y tick labels .. legend) horizontally; iterate because positions depend on the draw
    for _ in range(3):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        place_label(r)
        fig.canvas.draw()
        tb = fig.get_tightbbox(r)                 # inches
        pos = ax.get_position()
        shift = ((W - tb.x1) - tb.x0) / 2 / W
        ax.set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pos = ax.get_position()
    tb = fig.get_tightbbox(r)
    lb = leg.get_window_extent(r).transformed(fig.transFigure.inverted())
    ab = ax.get_window_extent(r).transformed(fig.transFigure.inverted())
    inside = bool(tb.x0 >= 0 and tb.y0 >= 0 and tb.x1 <= W and tb.y1 <= H)
    legend_clear = bool(lb.x0 > ab.x1)            # legend lies right of the plot area, so it cannot cover a line
    xt = [t.get_text() for t, v in zip(ax.get_xticklabels(), ax.get_xticks()) if xlim[0] <= v <= xlim[1]]
    yt = [t.get_text() for t, v in zip(ax.get_yticklabels(), ax.get_yticks()) if ylim[0] <= v <= ylim[1]]
    p = FIG / "F1_trajectory_topview_ppt.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    np.savez(FIG / "F1_trajectory_topview_ppt_data.npz", gt_xy=g2, est_xy=e2)
    side = {"figure": p.name, "figsize_in": list(F1_IN), "dpi": DPI,
            "labels": ["Ground truth", "DROID-SLAM", "m"],
            "tick_labels": {"x": xt, "y": yt},
            "fonts_pt": {"tick": TICK_PT, "legend": LEGEND_PT, "axis_unit": TICK_PT},
            "line_width_pt": {"ground_truth": GT_LW, "droid_slam": EST_LW},
            "axes_bbox_fig": [pos.x0, pos.y0, pos.x1, pos.y1],
            "legend_bbox_fig": [lb.x0, lb.y0, lb.x1, lb.y1],
            "all_text_inside_figure": inside, "legend_right_of_plot_area": legend_clear,
            "numbers": {"n_points": int(len(g2))},
            "note": "same data as T-012 F1: evo-associated poses, DROID-SLAM Sim(3)-aligned to ground truth (evo), "
                    "top view = first two principal directions (PCA) of the ground-truth positions, equal axis scale; "
                    "axes_bbox_fig read with ax.get_position() after fig.canvas.draw() (after the aspect adjustment)"}
    with open(p.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2)
    return p, side, g2, e2


def fig_depth():
    import torch
    old = json.loads((T012 / "figures" / "F2_depth_keyframe.json").read_text(encoding="utf-8"))["numbers"]
    rec = torch.load(RD / "reconstruction.pth", map_location="cpu")
    k = int(old["keyframe_index"])
    ts = float(rec["tstamps"][k])
    img = rec["images"][k].numpy().transpose(1, 2, 0)[:, :, ::-1]   # BGR -> RGB
    d = rec["disps"][k].numpy()
    lo, hi = float(old["disp_p2"]), float(old["disp_p98"])          # colour scale from the T-012 sidecar
    lo_re, hi_re = (float(x) for x in np.percentile(d, [2, 98]))  # recomputed, only as a cross-check
    W, H = F2_IN
    w = (W - GAP_IN) / 2
    fig = plt.figure(figsize=F2_IN, dpi=DPI, facecolor="white")
    for x0, data in [(0.0, img), ((w + GAP_IN) / W, d)]:
        ax = fig.add_axes([x0, 0.0, w / W, 1.0])
        if data is img:
            ax.imshow(img, aspect="auto")
        else:
            ax.imshow(d, cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
        ax.set_axis_off()
    p = FIG / "F2_depth_keyframe_ppt.png"
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    side = {"figure": p.name, "figsize_in": list(F2_IN), "dpi": DPI, "labels": [],
            "panels_in": {"width": w, "height": H, "gap": GAP_IN},
            "image_shape_hw": [int(img.shape[0]), int(img.shape[1])], "disp_shape_hw": [int(d.shape[0]), int(d.shape[1])],
            "numbers": {"keyframe_index": k, "tstamp": ts, "disp_p2": lo, "disp_p98": hi},
            "check": {"tstamp_t012": float(old["tstamp"]), "disp_p2_recomputed": lo_re, "disp_p98_recomputed": hi_re},
            "note": "left: keyframe image (BGR->RGB), right: its disps (video.disps_up) in viridis with the T-012 "
                    "colour scale; no axes, no text; captions are PPT text boxes (see index.html)"}
    with open(p.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2)
    return p, side, len(rec["tstamps"])


def px(p):
    from PIL import Image
    with Image.open(p) as im:
        return im.size


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m12 = json.loads((T012 / "metrics.json").read_text(encoding="utf-8"))["summary"]
    ate_re, gt, est = aligned_positions()
    p1, s1, g2, e2 = fig_traj(gt, est)
    p2, s2, n_kf = fig_depth()
    rms2d = float(np.sqrt(((g2 - e2) ** 2).sum(1).mean()))

    sz1, sz2 = px(p1), px(p2)
    want1 = (round(F1_IN[0] * DPI), round(F1_IN[1] * DPI))
    want2 = (round(F2_IN[0] * DPI), round(F2_IN[1] * DPI))
    ax1 = s1["axes_bbox_fig"]
    ok1 = (abs(sz1[0] - want1[0]) <= 2 and abs(sz1[1] - want1[1]) <= 2 and s1["fonts_pt"]["tick"] >= 11
           and s1["fonts_pt"]["legend"] >= 12 and (ax1[3] - ax1[1]) >= 0.70 and len(s1["labels"]) <= 4
           and g2.shape == e2.shape == (m12["n_ate_matched"], 2) and rms2d <= m12["ate_rmse_m"] + 1e-6)
    o2 = json.loads((T012 / "figures" / "F2_depth_keyframe.json").read_text(encoding="utf-8"))["numbers"]
    n2 = s2["numbers"]
    ok2 = (abs(sz2[0] - want2[0]) <= 2 and abs(sz2[1] - want2[1]) <= 2 and s2["labels"] == []
           and n2["keyframe_index"] == o2["keyframe_index"] and abs(n2["tstamp"] - o2["tstamp"]) <= 1e-9
           and abs(n2["disp_p2"] - o2["disp_p2"]) <= 1e-6 and abs(n2["disp_p98"] - o2["disp_p98"]) <= 1e-6)

    foot = ("Trajectory: DROID-SLAM estimate after Sim(3) alignment to the TUM ground truth (evo, "
            f"{len(g2)} associated poses); top view along the two principal directions of the ground-truth path.")
    with open(FIG / "index.html", "w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>T-013 slide-14 figures at final size</title></head>
<body>
<h1>T-013: slide 14 figures re-plotted at their final size (400 dpi)</h1>
<h2>F1 - trajectory top view ({F1_IN[0]} x {F1_IN[1]} in, {sz1[0]} x {sz1[1]} px)</h2>
<figure>
  <img src="{p1.name}" alt="trajectory top view" style="width:{F1_IN[0]}in">
  <figcaption>Ground truth (dark grey) and DROID-SLAM (orange), {len(g2)} associated poses; tick labels {TICK_PT} pt, legend {LEGEND_PT} pt. Plotted data: <a href="F1_trajectory_topview_ppt_data.npz">F1_trajectory_topview_ppt_data.npz</a>, sidecar: <a href="F1_trajectory_topview_ppt.json">F1_trajectory_topview_ppt.json</a>.</figcaption>
</figure>
<h2>F2 - keyframe and inverse depth ({F2_IN[0]} x {F2_IN[1]} in, {sz2[0]} x {sz2[1]} px)</h2>
<figure>
  <img src="{p2.name}" alt="keyframe and inverse depth" style="width:{F2_IN[0]}in">
  <figcaption>Keyframe {n2['keyframe_index']} of {n_kf} (stream index {n2['tstamp']:.0f}); viridis colour scale {n2['disp_p2']:.4f} .. {n2['disp_p98']:.4f} (T-012 2-98 percentile). No text inside the figure. Sidecar: <a href="F2_depth_keyframe_ppt.json">F2_depth_keyframe_ppt.json</a>.</figcaption>
</figure>
<h2>Text for the PPT (text boxes, editable)</h2>
<ul>
  <li>F2 caption under the left panel: <b>Keyframe</b></li>
  <li>F2 caption under the right panel: <b>Inverse depth (bright = near)</b></li>
  <li>Slide 14 footnote (alignment): <b>{foot}</b></li>
</ul>
</body>
</html>
""")

    t_disp = datetime.fromisoformat(json.loads((TD / "dispatch.json").read_text(encoding="utf-8-sig"))["dispatched_at"])
    elapsed = (datetime.now(t_disp.tzinfo) - t_disp).total_seconds() / 60
    s = {"n_figures_ok": int(ok1) + int(ok2), "f1_n_points": int(len(g2)), "f1_rms_2d_m": rms2d,
         "t012_ate_rmse_m": m12["ate_rmse_m"], "ate_rmse_m_recomputed": ate_re,
         "f1_axes_height_frac": ax1[3] - ax1[1], "f1_tick_pt": TICK_PT, "f1_legend_pt": LEGEND_PT,
         "f2_keyframe_index": n2["keyframe_index"], "f2_tstamp": n2["tstamp"],
         "f2_disp_p2": n2["disp_p2"], "f2_disp_p98": n2["disp_p98"],
         "f1_figsize_in": list(F1_IN), "f2_figsize_in": list(F2_IN), "dpi": DPI, "f2_gap_in": GAP_IN,
         "crit_axes_height_min": 0.70,
         "figure_sizes_px": {p1.name: list(sz1), p2.name: list(sz2)},
         "elapsed_min": round(elapsed, 1)}
    m = {"ticket": T, "method": "droid_slam_mono (re-plot of T-012 results; no SLAM run)",
         "eval_cmd": "python scripts/T-013_replot.py (reads results/T-012/" + SEQ + "_r0/traj_est.tum + reconstruction.pth "
                     "and the TUM groundtruth.txt; evo read_tum_trajectory_file + sync.associate_trajectories + "
                     "main_ape.ape translation_part, align=True, correct_scale=True, as scripts/T-012_eval.py)",
         "runs": [{"condition": "replot", "run": 0, "status": "ok" if (ok1 and ok2) else "failed",
                   "dir": "research/tickets/T-013/figures"}],
         "summary": s}
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    print(json.dumps({"s": s, "f1_side": s1, "f2_side": s2}, indent=2))


if __name__ == "__main__":
    main()
