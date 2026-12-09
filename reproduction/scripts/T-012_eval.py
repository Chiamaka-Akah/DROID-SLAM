"""T-012 evaluation: ate.json (evo, as evaluation_scripts/test_tum.py), keyframe comparison with T-011, two slide-14
figures with sidecars + index.html, metrics.json and ppt_numbers.md. Reads results only; no GPU."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Robotics\DroidSLAM")
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))
from _common import Tcw_to_cam_centers, umeyama_sim3_rmse  # noqa: E402  (same helpers as the acceptance check)

T = "T-012"
SEQ = "rgbd_dataset_freiburg3_long_office_household"
SEQDIR = ROOT / "data" / "tum" / SEQ
RD = ROOT / "results" / T / f"{SEQ}_r0"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
T011_PTH = ROOT / "results" / "T-011" / f"{SEQ}_r0" / "reconstruction.pth"
DROID = ROOT / "external" / "DROID-SLAM"


def ate():
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    import copy
    ref = file_interface.read_tum_trajectory_file(str(SEQDIR / "groundtruth.txt"))
    est = file_interface.read_tum_trajectory_file(str(RD / "traj_est.tum"))
    ref, est = sync.associate_trajectories(ref, est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    sim3 = np.asarray(res.np_arrays["alignment_transformation_sim3"])
    scale = float(np.cbrt(np.linalg.det(sim3[:3, :3])))
    est_al = copy.deepcopy(est)
    est_al.align(ref, correct_scale=True)
    a = {"ate_rmse_m": float(res.stats["rmse"]), "n_matched": int(len(ref.timestamps)), "sim3_scale": scale}
    with open(RD / "ate.json", "w", encoding="utf-8") as f:
        json.dump(a, f, indent=2)
    return a, ref.positions_xyz, est_al.positions_xyz


def kf_compare():
    import torch
    a = torch.load(RD / "reconstruction.pth", map_location="cpu")
    b = torch.load(T011_PTH, map_location="cpu")
    ta = {int(round(float(x))): i for i, x in enumerate(a["tstamps"].numpy())}
    tb = {int(round(float(x))): i for i, x in enumerate(b["tstamps"].numpy())}
    common = sorted(set(ta) & set(tb))
    ca = Tcw_to_cam_centers(a["poses"].numpy()[[ta[t] for t in common]])
    cb = Tcw_to_cam_centers(b["poses"].numpy()[[tb[t] for t in common]])
    rmse, _ = umeyama_sim3_rmse(ca, cb)
    return a, {"n_keyframes": len(a["tstamps"]), "n_keyframes_t011": len(b["tstamps"]),
               "kf_pos_rmse_vs_t011_m": rmse, "n_kf_common": len(common)}


def fig_traj(gt, est, n_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mu = gt.mean(0)
    _, _, vt = np.linalg.svd(gt - mu, full_matrices=False)
    P = vt[:2].T                                    # first two principal directions of the GT positions
    g2, e2 = (gt - mu) @ P, (est - mu) @ P
    fig = plt.figure(figsize=(10, 4), dpi=200)      # 2000 x 800 px
    ax = fig.add_axes([0.20, 0.12, 0.40, 0.84])
    ax.plot(g2[:, 0], g2[:, 1], color="0.25", lw=2.0, label="Ground truth")
    ax.plot(e2[:, 0], e2[:, 1], color="tab:orange", lw=1.6, label="DROID-SLAM (Sim(3)-aligned)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("[m]")
    ax.set_ylabel("[m]")
    ax.grid(alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=11)
    p = FIG / "F1_trajectory_topview.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    side = {"figure": p.name, "labels": ["Ground truth", "DROID-SLAM (Sim(3)-aligned)", "[m]"],
            "numbers": {"n_points": int(n_points)},
            "note": "top view = first two principal directions (PCA) of the associated ground-truth positions; "
                    "equal axis scale"}
    with open(p.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2)
    return p


def fig_depth(rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(rec["tstamps"])
    k = n // 2
    img = rec["images"][k].numpy().transpose(1, 2, 0)[:, :, ::-1]   # BGR -> RGB
    d = rec["disps"][k].numpy()
    lo, hi = np.percentile(d, [2, 98])
    fig = plt.figure(figsize=(12, 5), dpi=200)      # 2400 x 1000 px, aspect 2.4
    w = 0.47
    h = w * 12 / 5 * (d.shape[0] / d.shape[1])
    for i, (x, lab) in enumerate([(0.02, "Keyframe"), (0.51, "Estimated inverse depth (bright = near)")]):
        ax = fig.add_axes([x, 0.98 - h, w, h])
        if i == 0:
            ax.imshow(img)
        else:
            ax.imshow(d, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_axis_off()
        fig.text(x + w / 2, 0.98 - h - 0.025, lab, ha="center", va="top", fontsize=13)
    p = FIG / "F2_depth_keyframe.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    side = {"figure": p.name, "labels": ["Keyframe", "Estimated inverse depth (bright = near)"],
            "numbers": {"keyframe_index": int(k), "tstamp": float(rec["tstamps"][k]),
                        "disp_p2": float(lo), "disp_p98": float(hi)},
            "note": "keyframe n_keyframes // 2 of results/T-012/.../reconstruction.pth; disps = video.disps_up; "
                    "viridis, 2-98 percentile of this frame"}
    with open(p.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(side, f, indent=2)
    return p, k


def check_fig(p, lo, hi):
    from PIL import Image
    with Image.open(p) as im:
        w, h = im.size
    return w >= 1600 and lo <= w / h <= hi and p.stat().st_size <= 5 * 2 ** 20, (w, h)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    run = json.loads((RD / "run.json").read_text(encoding="utf-8"))
    a, gt, est = ate()
    rec, kf = kf_compare()
    p1 = fig_traj(gt, est, a["n_matched"])
    p2, k = fig_depth(rec)
    ok1, s1 = check_fig(p1, 2.4, 2.6)
    ok2, s2 = check_fig(p2, 2.3, 2.9)
    with open(FIG / "index.html", "w", encoding="utf-8") as f:
        f.write(f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>T-012 demo trajectory and depth</title></head>
<body>
<h1>T-012: official demo.py flow on TUM fr3/long_office_household (slide 14)</h1>
<figure>
  <img src="{p1.name}" alt="trajectory top view" style="max-width:100%">
  <figcaption>Top view of the camera trajectory: TUM motion-capture ground truth (grey) and the DROID-SLAM trajectory of all fed frames after Sim(3) alignment with evo (orange); {a['n_matched']} associated poses.</figcaption>
</figure>
<figure>
  <img src="{p2.name}" alt="keyframe depth" style="max-width:100%">
  <figcaption>Keyframe {k} of {kf['n_keyframes']} (stream index {float(rec['tstamps'][k]):.0f}): input image and the inverse depth that DROID-SLAM estimated for it (upsampled, viridis, 2-98 percentile).</figcaption>
</figure>
</body>
</html>
""")
    names_all = sorted(os.listdir(SEQDIR / "rgb"))
    ts_all = sorted(float(Path(n).stem) for n in names_all)
    dur = ts_all[-1] - ts_all[0]
    tm, mem = run["timing"], run["memory"]
    t_disp = datetime.fromisoformat(json.loads((TD / "dispatch.json").read_text(encoding="utf-8-sig"))["dispatched_at"])
    elapsed = (datetime.now(t_disp.tzinfo) - t_disp).total_seconds() / 60
    s = {"ate_rmse_m": a["ate_rmse_m"], "n_ate_matched": a["n_matched"], "sim3_scale": a["sim3_scale"],
         "n_frames_total": len(names_all), "n_frames_fed": run["n_frames_fed"], "n_keyframes": kf["n_keyframes"],
         "n_keyframes_t011": kf["n_keyframes_t011"], "kf_pos_rmse_vs_t011_m": kf["kf_pos_rmse_vs_t011_m"],
         "n_kf_common": kf["n_kf_common"],
         "video_duration_s": dur, "wall_s": run["wall_s"],
         "load_s": tm["load_s"], "track_s": tm["track_s"], "terminate_s": tm["terminate_s"], "save_s": tm["save_s"],
         "tracking_fps": run["n_frames_fed"] / tm["track_s"], "realtime_factor": dur / run["wall_s"],
         "peak_reserved_mb": mem["peak_reserved_mb"], "peak_reserved_gb": mem["peak_reserved_mb"] / 1024,
         "peak_alloc_mb": mem["peak_alloc_mb"], "vram_total_mb": mem["vram_total_mb"], "gpu_name": mem["gpu_name"],
         "n_figures_ok": int(ok1) + int(ok2), "figure_sizes_px": {p1.name: s1, p2.name: s2},
         "elapsed_min": round(elapsed, 1)}
    m = {"ticket": T, "method": "droid_slam_mono (official demo.py flow via scripts/T-012_run_demo_traj.py, defaults)",
         "eval_cmd": "python scripts/T-012_run_demo_traj.py " + SEQ + " (imports external/DROID-SLAM/demo.py; 5 IO flags as "
                     "T-011); python scripts/T-012_eval.py (evo read_tum_trajectory_file + sync.associate_trajectories + "
                     "main_ape.ape translation_part, align=True, correct_scale=True, as evaluation_scripts/test_tum.py)",
         "runs": [{"condition": SEQ, "run": 0, "status": run["status"], "exit_code": run["exit_code"],
                   "wall_s": run["wall_s"], "ate_rmse_m": a["ate_rmse_m"], "dir": f"results/{T}/{SEQ}_r0"}],
         "summary": s}
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

    cal = np.loadtxt(DROID / "calib" / "tum3.txt").ravel().tolist()
    cal_s = " ".join(f"{v:g}" for v in cal)
    # actual command line as run (T-011 official demo.py; T-012 passes the same 5 flags through the wrapper)
    a = run["args"]
    cmd = ("cd external/DROID-SLAM\npython demo.py \\\n"
           f"  --imagedir={a['imagedir']} \\\n  --calib={a['calib']} \\\n  --weights={a['weights']} \\\n"
           f"  --disable_vis \\\n  --reconstruction_path={a['reconstruction_path']}\n\n"
           "# T-012 (same flow + trajectory saving): python " + " ".join(run["cmd"][1:]))
    a = json.loads((RD / "ate.json").read_text(encoding="utf-8"))
    ppt = f"""# T-012 numbers for the slides (paste-ready)

## Slide 13 - Run configuration
- Sequence: TUM RGB-D fr3/long_office_household (`{SEQ}`)
- Calibration: `calib/tum3.txt` (official) - fx fy cx cy = {cal_s}
- Frames used: every 3rd of {len(names_all)} images = {run['n_frames_fed']} frames (default stride = 3) (summary.n_frames_total, summary.n_frames_fed)
- Keyframes: {kf['n_keyframes']} (summary.n_keyframes)
- Weights: droid.pth (official pretrained)
- Command (all algorithm parameters at demo.py defaults; T-012 runs the same flow through a wrapper that also saves the trajectory):
```
{cmd}
```

## Slide 14 - Results
- Camera trajectory: figures/F1_trajectory_topview.png; depth: figures/F2_depth_keyframe.png; reconstruction: T-011 F1_fr3_long_office_b.png
- RUNTIME: {run['wall_s']:.1f} s for the whole run, including loading the model and the final global BA (runs[0].wall_s; video length {dur:.1f} s, summary.video_duration_s)
- THROUGHPUT: {s['tracking_fps']:.1f} fps tracking ({run['n_frames_fed']} fed frames / {tm['track_s']:.1f} s tracking loop) (summary.tracking_fps)
- PEAK GPU MEMORY: {s['peak_reserved_gb']:.1f} GB reserved by PyTorch (summary.peak_reserved_mb = {mem['peak_reserved_mb']:.0f} MB / 1024)
- ATE (RMSE): {a['ate_rmse_m']:.3f} m, all fed frames, Sim(3)-aligned, evo ({a['n_matched']} poses matched to the TUM ground truth) (summary.ate_rmse_m)
- Measured on: {mem['gpu_name']}, single GPU, local Windows machine. Runtime = process wall clock; phases timed with time.perf_counter() and torch.cuda.synchronize(); memory = torch.cuda.max_memory_reserved() per phase, maximum over phases (memory.gpu_name, summary.peak_reserved_mb)

## Slide 16 - Comparison (our demo column)
- Localization accuracy: {a['ate_rmse_m']:.3f} m, all fed frames, Sim(3)-aligned, evo; fr3/long_office_household is not in the paper's tables, so not directly comparable (summary.ate_rmse_m)
- Runtime and GPU: {run['wall_s']:.1f} s total, {s['tracking_fps']:.1f} fps tracking, {s['peak_reserved_gb']:.1f} GB peak memory on 1x {mem['gpu_name']} (runs[0].wall_s, summary.tracking_fps, summary.peak_reserved_mb)
"""
    (TD / "ppt_numbers.md").write_text(ppt, encoding="utf-8")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
