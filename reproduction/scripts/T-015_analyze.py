"""T-015 analysis: equivalence of the probe-L1 run with T-012, keyframe ATE per stage, and six error-analysis figures
drawn at their final slide size (400 dpi). Reads results/T-015 (probe run), results/T-012 (trajectory, reconstruction,
ate.json) and the TUM sequence (groundtruth.txt, depth.txt, depth/*.png, rgb/). Writes only under
research/tickets/T-015/. F5 calls droid_backends.depth_filter on the GPU (as view_reconstruction.py)."""
import copy
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.collections import LineCollection       # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402
from matplotlib.text import Text                         # noqa: E402

ROOT = Path(r"D:\Robotics\DroidSLAM")
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))
from _common import Tcw_to_cam_centers, umeyama_sim3_rmse, replay_graph, read_tum, load_json  # noqa: E402

T = "T-015"
SEQ = "rgbd_dataset_freiburg3_long_office_household"
SEQDIR = ROOT / "data" / "tum" / SEQ
GT = SEQDIR / "groundtruth.txt"
RD = ROOT / "results" / T / f"{SEQ}_r0"
PD = RD / "probe"
T012 = ROOT / "results" / "T-012" / f"{SEQ}_r0"
DROID = ROOT / "external" / "DROID-SLAM"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
INTV = TD / "intervention"
STRIDE, DPI = 3, 400
LONG_SPAN, WORST_WIN = 20, 15
DEPTH_MAX_DT, DEPTH_FACTOR = 0.02, 5000.0
FILTER_THRESH, FILTER_COUNT = 0.005, 3
STAGES = ["kf_init", "frontend_end", "backend1_end", "backend2_end"]
TXT_PT, LEG_PT = 11, 12
GAP_IN = 0.08
BOX_EVID, BOX_DEPTH, BOX_HALF = (2.37, 1.05), (4.48, 1.65), (5.40, 3.00)
C_GT, C_BEFORE, C_AFTER, C_EDGE = "0.55", "tab:orange", "tab:blue", "tab:red"

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = TXT_PT

NAMES = sorted(os.listdir(SEQDIR / "rgb"))[::STRIDE]          # demo.py image_stream list; index = fid


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()


def fid_ts(fids):
    return np.array([float(Path(NAMES[int(f)]).stem) for f in fids])


# ----------------------------------------------------------------------------------------------- evo
def ape(ts, xyz):
    """evo as evaluation_scripts/test_tum.py: associate, translation APE, Sim(3). Also returns the Sim(3) (evo align)."""
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    ref = file_interface.read_tum_trajectory_file(str(GT))
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    q = np.tile([1.0, 0.0, 0.0, 0.0], (len(xyz), 1))
    est = PoseTrajectory3D(positions_xyz=xyz, orientations_quat_wxyz=q, timestamps=np.asarray(ts, float))
    ref, est = sync.associate_trajectories(ref, est)
    t_est = np.array(est.timestamps, float)
    est_al = copy.deepcopy(est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    R, t, s = est_al.align(ref, correct_scale=True)
    return {"rmse": float(res.stats["rmse"]), "n": len(ref.timestamps),
            "err": np.asarray(res.np_arrays["error_array"], float), "t_est": t_est,
            "ref_xyz": np.array(ref.positions_xyz), "est_al_xyz": np.array(est_al.positions_xyz),
            "sim3": (np.asarray(R, float), np.asarray(t, float), float(s))}


def apply_sim3(sim3, xyz):
    R, t, s = sim3
    return s * (R @ np.asarray(xyz, float).T).T + t


# ----------------------------------------------------------------------------------------------- figure helpers
class TopView:
    """First two principal directions (PCA) of the ground-truth positions (as T-012 / T-013 F1)."""

    def __init__(self, gt_xyz):
        self.mu = gt_xyz.mean(0)
        _, _, vt = np.linalg.svd(gt_xyz - self.mu, full_matrices=False)
        self.P = vt[:2].T

    def __call__(self, xyz):
        return (np.asarray(xyz, float) - self.mu) @ self.P


def limits(arrs, pad):
    a = np.vstack(arrs)
    return (a[:, 0].min() - pad, a[:, 0].max() + pad), (a[:, 1].min() - pad, a[:, 1].max() + pad)


def topview_axes(fig, size, x0_in, w_max_in, bottom, top, xlim, ylim):
    """Equal-scale axes, no ticks: height (top-bottom)*H unless the width limit binds."""
    W, H = size
    xr, yr = xlim[1] - xlim[0], ylim[1] - ylim[0]
    h_in = (top - bottom) * H
    w_in = h_in * xr / yr
    if w_in > w_max_in:
        w_in = w_max_in
        h_in = w_in * yr / xr
    y0 = bottom + ((top - bottom) * H - h_in) / 2 / H
    ax = fig.add_axes([x0_in / W, y0, w_in / W, h_in / H])
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return ax


def scale_bar(ax, pts, length=1.0, fs=TXT_PT):
    """1 m bar in the corner with the fewest trajectory points near it; label '1 m' above the bar."""
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    xr, yr = xlim[1] - xlim[0], ylim[1] - ylim[0]
    mx, my = 0.03 * xr, 0.04 * yr
    hb = 0.22 * yr                                   # bar + label height (data units, approximate)
    best = None
    for cx in ("left", "right"):
        for cy in ("bottom", "top"):
            x0 = xlim[0] + mx if cx == "left" else xlim[1] - mx - length
            yb = ylim[0] + my if cy == "bottom" else ylim[1] - my - hb
            box = (pts[:, 0] >= x0 - mx) & (pts[:, 0] <= x0 + length + mx) & (pts[:, 1] >= yb - my) & (pts[:, 1] <= yb + hb + my)
            n = int(box.sum())
            if best is None or n < best[0]:
                best = (n, x0, yb, cx, cy)
    n, x0, yb, cx, cy = best
    ax.plot([x0, x0 + length], [yb, yb], color="k", lw=1.5, solid_capstyle="butt")
    ax.text(x0 + length / 2, yb + 0.03 * yr, f"{length:g} m", ha="center", va="bottom", fontsize=fs)
    return {"corner": f"{cy}-{cx}", "n_points_near": n}


def inventory(fig):
    """Text actually drawn: (labels without tick labels, tick labels, smallest font, legend font)."""
    fig.canvas.draw()
    tick_ids, ticks, cats, sizes, leg = set(), [], [], [], None
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tk.label1, tk.label2):
                    tick_ids.add(id(lab))
                    if (ax.axison and axis.get_visible() and tk.get_visible() and lab.get_visible()
                            and lab.get_text().strip() and lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                        txt = lab.get_text()
                        (ticks if re.fullmatch(r"[-+]?[0-9.]+", txt.strip()) else cats).append(txt)
                        sizes.append(lab.get_fontsize())
            if not ax.axison:
                tick_ids.add(id(axis.label))
        lg = ax.get_legend()
        if lg is not None:
            leg = min(t.get_fontsize() for t in lg.get_texts())
    labels = list(cats)                              # category tick labels (e.g. bar names) are on-figure text
    for t in fig.findobj(Text):
        if id(t) in tick_ids or not t.get_visible() or not t.get_text().strip():
            continue
        labels.append(t.get_text())
        sizes.append(t.get_fontsize())
    return labels, ticks, (min(sizes) if sizes else None), leg


def center_h(fig, size):
    """Shift every axes horizontally so that the drawn content is centred in the figure (legends anchor to axes)."""
    W = size[0]
    for _ in range(2):
        fig.canvas.draw()
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        shift = ((W - tb.x1) - tb.x0) / 2 / W
        for a in fig.axes:
            p = a.get_position()
            a.set_position([p.x0 + shift, p.y0, p.width, p.height])


def save(fig, name, size, numbers, sources, extra=None, top_ax=None, center=False):
    if center:
        center_h(fig, size)
    labels, ticks, fmin, leg = inventory(fig)
    side = {"figure": name, "figsize_in": list(size), "dpi": DPI, "labels": labels, "tick_labels": ticks,
            "font_pt_min": fmin, "legend_pt": leg}
    if top_ax is not None:
        pos = top_ax.get_position()
        side["axes_height_frac"] = float(pos.height)
        side["axes_bbox_fig"] = [float(pos.x0), float(pos.y0), float(pos.x1), float(pos.y1)]
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    side["all_text_inside_figure"] = bool(tb.x0 >= -0.01 and tb.y0 >= -0.01 and tb.x1 <= size[0] + 0.01
                                          and tb.y1 <= size[1] + 0.01)
    side["sources"] = [rel(s) for s in sources]
    side["numbers"] = numbers
    if extra:
        side.update(extra)
    side["note_labels"] = ("labels = every on-figure text item except numeric axis / colour-bar tick labels (ticks are "
                           "allowed numbers, listed in tick_labels); font_pt_min covers labels and tick labels")
    fig.savefig(FIG / name, dpi=DPI, facecolor="white")
    plt.close(fig)
    with open((FIG / name).with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2)
    return side


def nice_ticks(vmax):
    for step in (0.5, 1, 2, 5, 10, 20):
        n = int(np.floor(vmax / step + 1e-9))
        if 1 <= n <= 2:
            return [step * i for i in range(n + 1)], step
    return [0, vmax], vmax


# ----------------------------------------------------------------------------------------------- run checks
def equivalence():
    import torch
    a = torch.load(RD / "reconstruction.pth", map_location="cpu")
    b = torch.load(T012 / "reconstruction.pth", map_location="cpu")
    ta = {int(round(float(x))): i for i, x in enumerate(a["tstamps"].numpy())}
    tb = {int(round(float(x))): i for i, x in enumerate(b["tstamps"].numpy())}
    common = sorted(set(ta) & set(tb))
    ca = Tcw_to_cam_centers(a["poses"].numpy()[[ta[t] for t in common]])
    cb = Tcw_to_cam_centers(b["poses"].numpy()[[tb[t] for t in common]])
    rmse, s = umeyama_sim3_rmse(ca, cb)
    return {"n_keyframes": len(a["tstamps"]), "n_keyframes_t012": len(b["tstamps"]), "n_kf_common": len(common),
            "kf_pos_rmse_vs_t012_m": rmse, "kf_sim3_scale_vs_t012": s}


def stage_centres(tag):
    z = np.load(PD / "state" / f"{tag}.npz")
    fid = z["fid"].astype(int)
    if tag == "kf_init":
        keep = ~z["removed"].astype(bool)
        return fid[keep], Tcw_to_cam_centers(z["T_cw_init"][keep])
    return fid, Tcw_to_cam_centers(z["T_cw"])


# ----------------------------------------------------------------------------------------------- depth inputs
def depth_inputs():
    import torch
    blob = torch.load(T012 / "reconstruction.pth", map_location="cpu")
    s3 = float(load_json(T012 / "ate.json")["sim3_scale"])
    disps = blob["disps"].numpy()[:, ::2, ::2].astype(np.float64)
    fids = np.rint(blob["tstamps"].numpy().astype(np.float64)).astype(int)
    rgb_ts = fid_ts(fids)
    rows = [ln.split() for ln in (SEQDIR / "depth.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]
    dts = np.array([float(a) for a, _ in rows])
    out = []
    for k in range(len(fids)):
        j = int(np.argmin(np.abs(dts - rgb_ts[k])))
        if abs(dts[j] - rgb_ts[k]) > DEPTH_MAX_DT:
            continue
        raw = cv2.imread(str(SEQDIR / rows[j][1]), cv2.IMREAD_UNCHANGED)
        kin = cv2.resize(raw, (512, 384), interpolation=cv2.INTER_NEAREST)[::2, ::2].astype(np.float64) / DEPTH_FACTOR
        valid = (kin > 0) & (disps[k] > 0)
        d = s3 / np.where(disps[k] > 0, disps[k], np.nan)
        out.append({"k": k, "fid": int(fids[k]), "depth_ts": float(dts[j]), "depth_file": rows[j][1],
                    "rgb_ts": float(rgb_ts[k]), "valid": valid, "d": d, "kin": kin,
                    "abs_rel": np.abs(d[valid] - kin[valid]) / kin[valid],
                    "ratio": np.maximum(d[valid] / kin[valid], kin[valid] / d[valid])})
    return out, blob, s3


def filter_mask():
    """view_reconstruction.py / scripts/T-011_render.py extract(): official multi-view consistency filter."""
    import torch
    sys.path.insert(0, str(DROID))
    sys.path.append(str(DROID / "droid_slam"))
    import droid_backends  # noqa: E402
    blob = torch.load(T012 / "reconstruction.pth")
    disps = blob["disps"].cuda()[..., ::2, ::2].contiguous()
    poses = blob["poses"].cuda()
    intr = 4 * blob["intrinsics"].cuda()
    index = torch.arange(len(disps), device="cuda")
    thresh = FILTER_THRESH * torch.ones_like(disps.mean(dim=[1, 2]))
    counts = droid_backends.depth_filter(poses, disps, intr[0], index, thresh)
    mask = ((counts >= FILTER_COUNT) & (disps > .25 * disps.mean())).cpu().numpy()
    return mask


# ----------------------------------------------------------------------------------------------- figures
def fig1(tv, a12):
    name = "F1_error_along_trajectory.png"
    err, e2 = a12["err"], tv(a12["est_al_xyz"])
    mm = np.convolve(err, np.ones(WORST_WIN) / WORST_WIN, mode="valid")
    s0 = int(np.argmax(mm))
    ci = s0 + WORST_WIN // 2
    all_ts = fid_ts(range(len(NAMES)))
    fstar = int(np.argmin(np.abs(all_ts - a12["t_est"][ci])))
    W, H = BOX_EVID
    xlim, ylim = limits([e2], 0.10)
    fig = plt.figure(figsize=BOX_EVID, dpi=DPI)
    ax = topview_axes(fig, BOX_EVID, 0.05, W - 0.75, 0.02, 0.98, xlim, ylim)
    vmax = float(err.max() * 100)
    ticks, step = nice_ticks(vmax)
    cmap = ListedColormap(plt.cm.Reds(np.linspace(0.28, 1.0, 256)))
    seg = np.stack([e2[:-1], e2[1:]], axis=1)
    lc = LineCollection(seg, cmap=cmap, norm=Normalize(0.0, vmax), linewidths=1.6, capstyle="round")
    lc.set_array((err[:-1] + err[1:]) / 2 * 100)
    ax.add_collection(lc)
    ax.plot([e2[ci, 0]], [e2[ci, 1]], "o", mfc="none", mec="k", ms=10, mew=1.4)
    sb = scale_bar(ax, e2)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.10 / W, 0.14, 0.07 / W, 0.72])
    cb = fig.colorbar(lc, cax=cax, ticks=ticks)
    cb.ax.set_yticklabels([f"{v:g}" for v in ticks])
    cb.ax.tick_params(labelsize=TXT_PT, length=2, pad=1.5, width=0.6)
    cb.outline.set_linewidth(0.6)
    cb.set_label("cm", fontsize=TXT_PT, labelpad=2)
    num = {"n_points": int(a12["n"]), "ate_rmse_m": a12["rmse"], "err_max_m": float(err.max()),
           "worst_center_fid": fstar, "worst_window_mean_m": float(mm[s0]),
           "worst_window_start_assoc": s0, "worst_center_assoc": ci, "worst_center_timestamp": float(a12["t_est"][ci])}
    side = save(fig, name, BOX_EVID, num, [T012 / "traj_est.tum", GT], center=True, extra=
                 {"colour_scale_cm": [0.0, vmax], "colormap": "Reds (0.28-1.0)", "scale_bar": sb,
                 "note": f"T-012 full trajectory, Sim(3)-aligned by evo, coloured by the evo APE error per associated "
                         f"pose; circle = centre of the {WORST_WIN}-pose moving-mean maximum; top view = PCA of the "
                         f"associated ground truth"}, top_ax=ax)
    return side, num


def fig2(tv, gt2, st):
    name = "F2_global_ba_before_after.png"
    W, H = BOX_EVID
    b, a = st["frontend_end"], st["backend2_end"]
    pb = tv(apply_sim3(b["sim3"], b["xyz"]))
    pa = tv(apply_sim3(a["sim3"], a["xyz"]))
    xlim, ylim = limits([gt2, pa], 0.10)
    fig = plt.figure(figsize=BOX_EVID, dpi=DPI)
    ax = topview_axes(fig, BOX_EVID, 0.04, W - 1.25, 0.02, 0.98, xlim, ylim)
    ax.plot(gt2[:, 0], gt2[:, 1], color=C_GT, lw=2.4, label="GT", solid_capstyle="round")
    ax.plot(pb[:, 0], pb[:, 1], color=C_BEFORE, lw=1.1, label="Before BA", solid_capstyle="round")
    ax.plot(pa[:, 0], pa[:, 1], color=C_AFTER, lw=1.1, label="After BA", solid_capstyle="round")
    pos = ax.get_position()
    ax.legend(loc="center left", bbox_to_anchor=(1 + 0.05 / (pos.width * W), 0.5), bbox_transform=ax.transAxes,
              frameon=False, fontsize=LEG_PT, handlelength=1.0, handletextpad=0.35, labelspacing=0.3, borderaxespad=0)
    num = {"ate_before_m": b["rmse"], "ate_after_m": a["rmse"], "n_kf_before": int(len(b["xyz"])),
           "n_kf_after": int(len(a["xyz"]))}
    side = save(fig, name, BOX_EVID, num, [PD / "state" / "frontend_end.npz", PD / "state" / "backend2_end.npz", GT],
                center=True, extra={"note": "keyframe camera centres before (frontend_end) and after (backend2_end) the two global BAs, "
                         "each Sim(3)-aligned to the ground truth by evo (own alignment); GT = associated ground truth "
                         "of the T-012 full trajectory; top view = PCA of that ground truth"}, top_ax=ax)
    return side, num


def fig3(tv, st, rows):
    name = "F3_long_range_edges.png"
    W, H = BOX_HALF
    r = min([x for x in rows if x.get("gid") == "be1"], key=lambda x: x["ev"])
    pos_kf = {int(f): k for k, f in enumerate(r["kf"])}
    span = np.array([abs(pos_kf[int(i)] - pos_kf[int(j)]) for i, j in r["active"]])
    a = st["backend2_end"]
    p2 = tv(apply_sim3(a["sim3"], a["xyz"]))
    xy = {int(f): p2[k] for k, f in enumerate(a["fid"])}
    path = np.array([xy[int(f)] for f in r["kf"]])
    long_pairs = sorted({tuple(sorted((int(i), int(j)))) for (i, j), s in zip(r["active"], span) if s > LONG_SPAN})
    xlim, ylim = limits([p2], 0.12)
    fig = plt.figure(figsize=BOX_HALF, dpi=DPI)
    ax = topview_axes(fig, BOX_HALF, 0.10, W - 2.2, 0.03, 0.97, xlim, ylim)
    segs = [[xy[i], xy[j]] for i, j in long_pairs]
    ax.add_collection(LineCollection(segs, colors=C_EDGE, linewidths=0.7, alpha=0.35))
    ax.plot(path[:, 0], path[:, 1], color="0.35", lw=1.8, solid_capstyle="round")
    sb = scale_bar(ax, path)
    pos = ax.get_position()
    handles = [Line2D([], [], color="0.35", lw=1.8), Line2D([], [], color=C_EDGE, lw=1.2, alpha=0.6)]
    ax.legend(handles, ["Keyframe path", "Long-range edges"], loc="center left",
              bbox_to_anchor=(1 + 0.12 / (pos.width * W), 0.5), bbox_transform=ax.transAxes, frameon=False,
              fontsize=LEG_PT, handlelength=1.6, borderaxespad=0)
    num = {"n_edges_be1": int(len(span)), "n_long_range": int((span > LONG_SPAN).sum()), "max_span_kf": int(span.max()),
           "n_long_range_pairs_drawn": len(long_pairs), "be1_call": int(r["call"]), "be1_ev": int(r["ev"]),
           "n_kf_be1": len(r["kf"])}
    side = save(fig, name, BOX_HALF, num, [PD / "graph.jsonl", PD / "state" / "backend2_end.npz", GT],
                center=True, extra={"scale_bar": sb,
                 "note": f"edges = 'active' of the first graph.jsonl row with gid be1 (smallest ev); long-range = "
                         f"keyframe-index span (position in that row's 'kf' list) > {LONG_SPAN}; counts use the directed "
                         f"active edges, drawn as unique undirected pairs; keyframe positions = backend2_end with the "
                         f"F2 'After' Sim(3)"}, top_ax=ax)
    return side, num


def fig4(dep, blob):
    name = "F4_depth_vs_kinect.png"
    k = len(blob["tstamps"]) // 2
    o = [x for x in dep if x["k"] == k][0]
    kv = o["kin"][o["valid"]]
    vmin, vmax = (float(v) for v in np.percentile(kv, [2, 98]))
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("0.85")
    W, H = BOX_DEPTH
    w = (W - GAP_IN) / 2
    fig = plt.figure(figsize=BOX_DEPTH, dpi=DPI, facecolor="white")
    kin_show = np.ma.masked_where(o["kin"] <= 0, o["kin"])
    d_show = np.ma.masked_invalid(o["d"])
    for x0, data in ((0.0, d_show), ((w + GAP_IN) / W, kin_show)):
        ax = fig.add_axes([x0, 0.0, w / W, 1.0])
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
        ax.set_axis_off()
    num = {"keyframe_index": k, "fid": o["fid"], "rgb_timestamp": o["rgb_ts"], "depth_timestamp": o["depth_ts"],
           "abs_rel_median": float(np.median(o["abs_rel"])), "vmin_m": vmin, "vmax_m": vmax,
           "n_valid_px": int(o["valid"].sum())}
    side = save(fig, name, BOX_DEPTH, num,
                [T012 / "reconstruction.pth", T012 / "ate.json", SEQDIR / "depth.txt", SEQDIR / o["depth_file"]],
                {"panels_in": {"width": w, "height": H, "gap": GAP_IN}, "colormap": "viridis_r (bright = near), "
                 "Kinect invalid = light grey",
                 "note": "left: DROID-SLAM depth = sim3_scale / disps[k, ::2, ::2] (T-012); right: nearest Kinect "
                         "frame (|dt| <= 0.02 s), INTER_NEAREST to 512x384, [::2, ::2], / 5000; same colour scale = "
                         "2-98 percentile of the valid Kinect depth of this frame"})
    return side, num, o


def kinect_registration(o, blob):
    """Intervention evidence: Kinect depth edges on the colour keyframe (fr3 is registered to the colour camera)."""
    k = o["k"]
    img = blob["images"][k].numpy().transpose(1, 2, 0)[:, :, ::-1].copy()        # BGR -> RGB, 384x512
    raw = cv2.imread(str(SEQDIR / o["depth_file"]), cv2.IMREAD_UNCHANGED)
    kin = cv2.resize(raw, (512, 384), interpolation=cv2.INTER_NEAREST).astype(np.float64) / DEPTH_FACTOR
    v = kin > 0
    e = np.zeros_like(v)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = kin[:kin.shape[0] - dy, :kin.shape[1] - dx], kin[dy:, dx:]
        va, vb = v[:v.shape[0] - dy, :v.shape[1] - dx], v[dy:, dx:]
        jump = va & vb & (np.abs(a - b) > 0.05 * np.minimum(a, b))
        e[:e.shape[0] - dy, :e.shape[1] - dx] |= jump
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ov = np.stack([gray] * 3, -1).astype(np.uint8)
    ov[e] = (255, 0, 0)
    fig = plt.figure(figsize=(5.12, 4.14), dpi=200)
    ax = fig.add_axes([0, 0, 1, 3.84 / 4.14])
    ax.imshow(ov, interpolation="nearest")
    ax.set_axis_off()
    fig.text(0.5, 0.985, f"Kinect depth edges (red) on keyframe {k} (fid {o['fid']}), |dt| = "
             f"{abs(o['depth_ts'] - o['rgb_ts']) * 1000:.1f} ms", ha="center", va="top", fontsize=9)
    INTV.mkdir(parents=True, exist_ok=True)
    fig.savefig(INTV / "kinect_registration.png", dpi=200, facecolor="white")
    plt.close(fig)
    with open(INTV / "kinect_registration.json", "w", encoding="utf-8") as f:
        json.dump({"keyframe_index": k, "fid": o["fid"], "rgb_timestamp": o["rgb_ts"], "depth_timestamp": o["depth_ts"],
                   "depth_file": o["depth_file"], "edge_rule": "neighbouring valid Kinect pixels differing by > 5%",
                   "n_edge_px": int(e.sum()),
                   "sources": [rel(T012 / "reconstruction.pth"), rel(SEQDIR / o["depth_file"])]}, f, indent=2)


def fig5(dep, mask):
    name = "F5_filter_depth_error.png"
    kept, removed = [], []
    for o in dep:
        mk = mask[o["k"]][o["valid"]]
        kept.append(o["abs_rel"][mk])
        removed.append(o["abs_rel"][~mk])
    kept, removed = np.concatenate(kept), np.concatenate(removed)
    mk_, mr_ = float(np.median(kept)), float(np.median(removed))
    W, H = BOX_HALF
    fig = plt.figure(figsize=BOX_HALF, dpi=DPI)
    ax = fig.add_axes([0.16, 0.13, 0.80, 0.82])
    ax.bar([0, 1], [mk_ * 100, mr_ * 100], width=0.55, color=[C_AFTER, "0.6"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Kept", "Removed"], fontsize=LEG_PT)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Median depth error [%]", fontsize=LEG_PT)
    ax.tick_params(axis="y", labelsize=TXT_PT)
    ax.tick_params(axis="x", length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    num = {"abs_rel_median_kept": mk_, "abs_rel_median_removed": mr_, "frac_kept": float(kept.size / (kept.size + removed.size)),
           "n_px_kept": int(kept.size), "n_px_removed": int(removed.size)}
    side = save(fig, name, BOX_HALF, num, [T012 / "reconstruction.pth", T012 / "ate.json", SEQDIR / "depth.txt"],
                {"note": "official view_reconstruction.py filter (droid_backends.depth_filter, thresh 0.005, count >= 3 "
                         "and disp > 0.25 x mean) on the T-012 reconstruction; abs_rel pooled over all keyframes with a "
                         "Kinect frame, Kinect-valid pixels only"})
    return side, num


def fig6(fstar):
    name = "F6_confidence_near_largest_error.png"
    best, allm, files = None, [], []
    for p in sorted((PD / "dense").glob("upd_*.npz")):
        z = np.load(p)
        if str(z["phase"]) != "frontend":
            continue
        files.append(p)
        ii, jj = z["ii"].astype(int), z["jj"].astype(int)
        w = z["weight"]
        wm = w.mean(-1) if w.shape[-1] == 2 else w.mean(1)
        call = int(re.search(r"upd_(\d+)", p.name).group(1))
        for e in range(len(ii)):
            m = float(wm[e].mean())
            allm.append(m)
            key = (abs(int(ii[e]) - fstar), abs(int(jj[e]) - int(ii[e])), -call, e)
            if best is None or key < best[0]:
                best = (key, p, e, int(ii[e]), int(jj[e]), m, wm[e].astype(np.float32), int(z["step"]) if "step" in z else None)
    _, p, e, fi, fj, m, wmap, step = best
    img = cv2.imread(str(SEQDIR / "rgb" / NAMES[fi]))
    img = cv2.resize(img, (512, 384))[:, :, ::-1]                     # demo.py image_stream resize, BGR -> RGB
    conf = np.kron(wmap, np.ones((8, 8), np.float32))
    W, H = BOX_EVID
    w = (W - GAP_IN) / 2
    h = w * 3 / 4
    fig = plt.figure(figsize=BOX_EVID, dpi=DPI, facecolor="white")
    y0 = (H - h) / 2 / H
    for x0, data in ((0.0, img), ((w + GAP_IN) / W, conf)):
        ax = fig.add_axes([x0, y0, w / W, h / H])
        if data is img:
            ax.imshow(img, aspect="auto")
        else:
            ax.imshow(conf, cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_axis_off()
    num = {"upd_file": p.name, "edge": int(e), "fid": fi, "jj": fj, "delta_fid_to_worst": abs(fi - fstar),
           "weight_mean_shown": m, "weight_mean_median_all": float(np.median(allm)), "worst_center_fid": fstar,
           "n_frontend_upd_files": len(files), "n_frontend_edges": len(allm), "step": step}
    side = save(fig, name, BOX_EVID, num, [p, SEQDIR / "rgb" / NAMES[fi]],
                {"panels_in": {"width": w, "height": h, "gap": GAP_IN},
                 "note": "left: input image fid = ii (demo.py resize to 384x512, BGR->RGB); right: mean of the two "
                         "weight channels of the chosen edge (48x64, nearest x8), grey 0 (black) .. 1 (white); edge rule: "
                         "min |ii - f*|, then min |jj - ii|, then latest call, then lowest edge index"})
    return side, num, files


def fig_ok(side, size, max_txt, topview):
    from PIL import Image
    with Image.open(FIG / side["figure"]) as im:
        w, h = im.size
    ok = abs(w - round(size[0] * DPI)) <= 2 and abs(h - round(size[1] * DPI)) <= 2
    ok = ok and (FIG / side["figure"]).stat().st_size <= 5 * 2 ** 20
    if max_txt == 0:
        ok = ok and side["labels"] == []
    else:
        ok = ok and 0 < len(side["labels"]) <= max_txt and all(x.isascii() for x in side["labels"])
        ok = ok and side["font_pt_min"] >= 11 and (side["legend_pt"] is None or side["legend_pt"] >= 12)
    if topview:
        ok = ok and side["axes_height_frac"] >= 0.70
    ok = ok and all((ROOT / s).exists() for s in side["sources"]) and side["all_text_inside_figure"]
    return bool(ok), [w, h]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    run = load_json(RD / "run.json")
    ro = load_json(PD / "readonly.json")
    n_rows, badcalls, rows = replay_graph(PD)
    probe_mb = sum(p.stat().st_size for p in PD.rglob("*") if p.is_file()) / 2 ** 20
    eq = equivalence()
    t15 = read_tum(RD / "traj_est.tum")
    ate_probe = ape(t15[:, 0], t15[:, 1:4])

    st = {}
    for tag in STAGES:
        fid, xyz = stage_centres(tag)
        r = ape(fid_ts(fid), xyz)
        r.update(fid=fid, xyz=xyz)
        st[tag] = r

    t12 = read_tum(T012 / "traj_est.tum")
    a12 = ape(t12[:, 0], t12[:, 1:4])
    tv = TopView(a12["ref_xyz"])
    gt2 = tv(a12["ref_xyz"])

    s1, n1 = fig1(tv, a12)
    s2, n2 = fig2(tv, gt2, st)
    s3, n3 = fig3(tv, st, rows)
    dep, blob, s3scale = depth_inputs()
    s4, n4, o4 = fig4(dep, blob)
    kinect_registration(o4, blob)
    mask = filter_mask()
    s5, n5 = fig5(dep, mask)
    s6, n6, upd_fr = fig6(n1["worst_center_fid"])

    per = [float(np.median(o["abs_rel"])) for o in dep if o["abs_rel"].size]
    pooled = np.concatenate([o["abs_rel"] for o in dep])
    ratio = np.concatenate([o["ratio"] for o in dep])

    spec = {"F1_error_along_trajectory.png": (s1, BOX_EVID, 3, True),
            "F2_global_ba_before_after.png": (s2, BOX_EVID, 3, True),
            "F3_long_range_edges.png": (s3, BOX_HALF, 4, True),
            "F4_depth_vs_kinect.png": (s4, BOX_DEPTH, 0, False),
            "F5_filter_depth_error.png": (s5, BOX_HALF, 4, False),
            "F6_confidence_near_largest_error.png": (s6, BOX_EVID, 0, False)}
    fig_ok_map, px = {}, {}
    for nm, (sd, size, mt, tvw) in spec.items():
        fig_ok_map[nm], px[nm] = fig_ok(sd, size, mt, tvw)

    # ---- ppt_text.md
    c = lambda x: f"{x * 100:.1f} cm"   # noqa: E731
    pc = lambda x: f"{x * 100:.1f}%"    # noqa: E731
    ppt = {
        "F1_error_along_trajectory.png": [
            f"Largest error {c(n1['worst_window_mean_m'])} (circle), ATE {c(n1['ate_rmse_m'])}",
            "Colour: position error per frame after Sim(3) alignment"],
        "F2_global_ba_before_after.png": [
            f"Keyframe ATE: {c(n2['ate_before_m'])} before global BA, {c(n2['ate_after_m'])} after"],
        "F3_long_range_edges.png": [
            f"{n3['n_long_range']} of {n3['n_edges_be1']} global-BA edges join keyframes more than {LONG_SPAN} apart",
            "Thin lines: keyframes seen far apart in time but looking at the same place (loop closure)"],
        "F4_depth_vs_kinect.png": [
            "Left: DROID-SLAM depth (monocular, Sim(3) scale)",
            "Right: Kinect depth",
            f"Colour scale {n4['vmin_m']:.1f}-{n4['vmax_m']:.1f} m (bright = near, grey = no Kinect depth)",
            f"Median depth error {pc(float(np.median(pooled)))} over all keyframes"],
        "F5_filter_depth_error.png": [
            f"Median depth error: kept {pc(n5['abs_rel_median_kept'])}, removed {pc(n5['abs_rel_median_removed'])}",
            f"The official filter keeps {pc(n5['frac_kept'])} of the pixels with Kinect depth"],
        "F6_confidence_near_largest_error.png": [
            "Left: Input frame",
            "Right: Confidence (dark = low)",
            f"This frame is {n6['delta_fid_to_worst']} input frames (every 3rd image) from the largest-error segment"],
    }
    with open(FIG / "ppt_text.md", "w", encoding="utf-8") as f:
        f.write("# T-015 text boxes for the PPT (English)\n\n")
        for nm, lines in ppt.items():
            f.write(f"## {nm}\n\n" + "\n".join(f"- {x}" for x in lines) + "\n\n")

    # ---- index.html
    say = {"F1_error_along_trajectory.png": "Where along the loop the error is largest (circle = worst 15-frame segment).",
           "F2_global_ba_before_after.png": "The final global BA pulls the frontend-only keyframe path back to the ground truth.",
           "F3_long_range_edges.png": "The global-BA frame graph links keyframes far apart in time that see the same place: loop closure.",
           "F4_depth_vs_kinect.png": "Monocular dense depth times the trajectory Sim(3) scale matches the Kinect depth.",
           "F5_filter_depth_error.png": "Pixels removed by the official multi-view consistency filter have a much larger depth error.",
           "F6_confidence_near_largest_error.png": "Per-pixel confidence of the network near the largest-error segment."}
    with open(FIG / "index.html", "w", encoding="utf-8") as f:
        f.write('<!DOCTYPE html>\n<html lang="en">\n<head><meta charset="utf-8"><title>T-015 error-analysis figures'
                '</title></head>\n<body>\n<h1>T-015: error-analysis figures at final slide size (400 dpi)</h1>\n'
                '<p>Text for the slide text boxes: <a href="ppt_text.md">ppt_text.md</a>. Intervention check: '
                '<a href="../intervention/kinect_registration.png">kinect_registration.png</a>.</p>\n')
        for nm, (sd, size, _, _) in spec.items():
            f.write(f'<h2>{nm} ({size[0]} x {size[1]} in, {px[nm][0]} x {px[nm][1]} px)</h2>\n<figure>\n'
                    f'  <img src="{nm}" alt="{nm}" style="width:{size[0]}in">\n'
                    f'  <figcaption>{say[nm]} Sidecar: <a href="{Path(nm).with_suffix(".json").name}">'
                    f'{Path(nm).with_suffix(".json").name}</a>.</figcaption>\n</figure>\n<p>Sources:</p>\n<ul>\n')
            for s in sd["sources"]:
                f.write(f"  <li><code>{s}</code></li>\n")
            f.write("</ul>\n")
        f.write("</body>\n</html>\n")

    # ---- metrics.json
    t_disp = datetime.fromisoformat(json.loads((TD / "dispatch.json").read_text(encoding="utf-8-sig"))["dispatched_at"])
    elapsed = (datetime.now(t_disp.tzinfo) - t_disp).total_seconds() / 60
    n_fig = int(sum(fig_ok_map.values()))
    s = {"n_frames_fed": run["n_frames_fed"], "n_keyframes": eq["n_keyframes"], "n_keyframes_t012": eq["n_keyframes_t012"],
         "kf_pos_rmse_vs_t012_m": eq["kf_pos_rmse_vs_t012_m"], "n_kf_common": eq["n_kf_common"],
         "kf_sim3_scale_vs_t012": eq["kf_sim3_scale_vs_t012"],
         "readonly_n_callbacks": ro["n_callbacks"], "readonly_n_mismatch": ro["n_mismatch"],
         "graph_replay_n_rows": n_rows, "graph_replay_n_mismatch": len(badcalls),
         "probe_size_mb": round(probe_mb, 2), "n_upd_frontend": len(upd_fr),
         "probe_dense_files": run.get("probe_meta", {}).get("dense_files"),
         "ate_rmse_probe_run_m": ate_probe["rmse"], "ate_rmse_t012_m": a12["rmse"],
         "probe_run_err_max_m": float(ate_probe["err"].max()), "probe_run_err_argmax_assoc": int(ate_probe["err"].argmax()),
         "probe_run_n_assoc_err_diff_gt_1cm": int((np.abs(ate_probe["err"] - a12["err"]) > 0.01).sum())
         if len(ate_probe["err"]) == len(a12["err"]) else None,
         "stage_ate_m": {k: st[k]["rmse"] for k in STAGES}, "stage_n_matched": {k: st[k]["n"] for k in STAGES},
         "stage_n_kf": {k: int(len(st[k]["fid"])) for k in STAGES},
         "stage_ate_ratio_before_after": st["frontend_end"]["rmse"] / st["backend2_end"]["rmse"],
         "err_max_m": n1["err_max_m"], "worst_center_fid": n1["worst_center_fid"],
         "worst_window_mean_m": n1["worst_window_mean_m"],
         "n_edges_be1": n3["n_edges_be1"], "n_long_range": n3["n_long_range"], "max_span_kf": n3["max_span_kf"],
         "long_range_frac": n3["n_long_range"] / n3["n_edges_be1"],
         "depth_sim3_scale_t012": s3scale, "depth_n_kf": len(dep), "depth_n_valid_px": int(pooled.size),
         "depth_abs_rel_median_kf": float(np.median(per)), "depth_abs_rel_median_pooled": float(np.median(pooled)),
         "depth_delta1_pooled": float((ratio < 1.25).mean()),
         "f4_keyframe_index": n4["keyframe_index"], "f4_abs_rel_median": n4["abs_rel_median"],
         "f4_vmin_m": n4["vmin_m"], "f4_vmax_m": n4["vmax_m"],
         "f5_abs_rel_median_kept": n5["abs_rel_median_kept"], "f5_abs_rel_median_removed": n5["abs_rel_median_removed"],
         "f5_frac_kept": n5["frac_kept"],
         "f5_removed_over_kept": n5["abs_rel_median_removed"] / n5["abs_rel_median_kept"],
         "f6_delta_fid_to_worst": n6["delta_fid_to_worst"], "f6_weight_mean_shown": n6["weight_mean_shown"],
         "f6_weight_mean_median_all": n6["weight_mean_median_all"],
         "figures_ok": fig_ok_map, "figure_sizes_px": px, "n_figures_ok": n_fig,
         "probe_run_wall_s": run["wall_s"], "probe_run_track_s": run["timing"]["track_s"],
         "probe_run_terminate_s": run["timing"]["terminate_s"],
         "elapsed_min": round(elapsed, 1)}
    m = {"ticket": T, "method": "droid_slam_mono (official demo.py flow, TUM fr3, probe L1)",
         "eval_cmd": ("python scripts/T-015_run_demo_probe.py " + SEQ + " ; python scripts/T-015_analyze.py "
                      "(evo read_tum_trajectory_file + sync.associate_trajectories + main_ape.ape translation_part, "
                      "align=True, correct_scale=True, as evaluation_scripts/test_tum.py)"),
         "runs": [{"condition": SEQ, "run": 0, "status": run["status"], "wall_s": run["wall_s"],
                   "ate_rmse_m": ate_probe["rmse"], "dir": rel(RD)}],
         "summary": s}
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)
    print(json.dumps({k: v for k, v in s.items() if k not in ("figure_sizes_px",)}, indent=1))
    for nm, (sd, *_r) in spec.items():
        print(nm, fig_ok_map[nm], sd["labels"], sd.get("tick_labels"), sd["font_pt_min"], sd["legend_pt"],
              sd.get("axes_height_frac"), sd["all_text_inside_figure"])


if __name__ == "__main__":
    main()
