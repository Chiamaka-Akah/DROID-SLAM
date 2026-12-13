"""T-022 step 5 (no ground truth): metrics from run.json / traj_est.tum / reconstruction.pth plus the evidence.

  - intervention/input_first_mid_last.jpg: first / mid / last fed frame as produced by demo.image_stream
    (cv2.undistort with the calib file, resize, crop to /8) = the tensors that go into the network.
  - figures/trajectory_topdown.png: camera centres on the first two PCA axes (only if a trajectory exists).
  - metrics.json. Values that the run did not produce are null.
Read only on results/ and on the old image folder. CPU only.
"""
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
T = "T-022"
TD = ROOT / "research" / "tickets" / T
RUN = ROOT / "results" / T / "isec_1st_floor_cam1_half_r0"
IMAGEDIR = Path(r"D:\Robotics\Droid-SLAM-deprated\data\derived\nufr_m3f\isec_1st_floor_s0\cam1")
CALIB = ROOT / "configs" / "T-022_nufr_isec_cam1.txt"
STRIDE = 3  # demo.py default (the run's args are checked against demo.py by the acceptance script)


def input_frames(n_fed):
    """First / mid / last fed frame exactly as demo.image_stream yields them."""
    os.chdir(DROID)
    sys.path.insert(0, str(DROID))
    import demo  # official demo.py (read only)
    want = {0, n_fed // 2, n_fed - 1}
    tiles, shape = [], None
    for t, image, intr in demo.image_stream(str(IMAGEDIR), str(CALIB), STRIDE):
        if t in want:
            img = np.ascontiguousarray(image[0].permute(1, 2, 0).numpy())  # BGR uint8, as fed to the network
            shape = img.shape
            lab = {0: "first", n_fed // 2: "mid", n_fed - 1: "last"}[t]
            cv2.rectangle(img, (0, 0), (190, 34), (0, 0, 0), -1)
            cv2.putText(img, f"{lab} (fed {t})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
            tiles.append(img)
    out = TD / "intervention" / "input_first_mid_last.jpg"
    gap = np.full((shape[0], 6, 3), 255, np.uint8)
    cv2.imwrite(str(out), np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], axis=1),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return list(shape[:2])


def traj_stats(a):
    c = a[:, 1:4]
    path = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    x = c - c.mean(0)
    _u, s, vt = np.linalg.svd(x, full_matrices=False)
    planarity = float(s[2] / s[0])
    return path, planarity, x @ vt[:2].T


def topdown(xy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(xy[:, 0], xy[:, 1], "-", color="tab:blue", lw=1.5, label="camera path")
    ax.plot(*xy[0], "o", color="tab:green", ms=8, label="start")
    ax.plot(*xy[-1], "s", color="tab:red", ms=8, label="end")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("PCA axis 1 [DROID units (monocular, no scale)]")
    ax.set_ylabel("PCA axis 2 [DROID units (monocular, no scale)]")
    ax.set_title("NUFR-M3F ISEC 1st floor, cam1 (first half): top-down trajectory")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(TD / "figures" / "trajectory_topdown.png", dpi=150)
    plt.close(fig)


def main():
    rj = json.loads((RUN / "run.json").read_text(encoding="utf-8"))
    names = sorted(os.listdir(IMAGEDIR))
    fed = names[::STRIDE]
    mem = rj.get("memory", {}) or {}
    timing = rj.get("timing", {}) or {}
    err = (RUN / "stderr.log").read_text(encoding="utf-8", errors="replace")
    run = {"condition": "cam1_half", "run": 0, "status": rj["status"], "dir": f"results/{T}/{RUN.name}",
           "exit_code": rj.get("exit_code"), "wall_s": rj.get("wall_s"), "track_s": timing.get("track_s"),
           "fps": None, "n_frames_total": len(names), "n_frames_fed": rj.get("n_frames_fed"),
           "n_keyframes": None, "last_kf_frac": None,
           "peak_reserved_mb": mem.get("peak_reserved_mb"), "vram_total_mb": mem.get("vram_total_mb"),
           "n_nonfinite": None, "path_length_units": None, "planarity_ratio": None}
    if run["track_s"] and run["n_frames_fed"]:
        run["fps"] = run["n_frames_fed"] / run["track_s"]
    m = re.search(r"Tried to allocate ([\d.]+) MiB\. GPU 0 has a total capacity of ([\d.]+) GiB of which ([\d.]+) GiB "
                  r"is free\. Of the allocated memory ([\d.]+) GiB is allocated by PyTorch, and ([\d.]+) MiB is reserved",
                  err)
    if m:
        run["oom_message"] = {"tried_to_allocate_mib": float(m.group(1)), "gpu_total_gib": float(m.group(2)),
                              "gpu_free_gib": float(m.group(3)), "allocated_by_pytorch_gib": float(m.group(4)),
                              "reserved_unallocated_mib": float(m.group(5)),
                              "where": "droid_frontend._initialize -> add_neighborhood_factors -> CorrBlock.corr"}
    if run["vram_total_mb"] is None:
        log = (ROOT / "logs" / f"{T}.log").read_text(encoding="utf-8", errors="replace")
        mm = re.search(r"GPU, \d+ MiB, (\d+) MiB", log)
        if mm:
            run["vram_total_mb"] = float(mm.group(1))
            run["vram_total_source"] = "nvidia-smi line in logs/T-022.log (child.json not written)"
    tum = RUN / "traj_est.tum"
    rec = RUN / "reconstruction.pth"
    xy = None
    if tum.exists():
        a = np.loadtxt(tum).reshape(-1, 8)
        run["n_nonfinite"] = int((~np.isfinite(a)).any(axis=1).sum())
        if run["n_nonfinite"] == 0:
            run["path_length_units"], run["planarity_ratio"], xy = traj_stats(a)
    if rec.exists():
        import torch
        r = torch.load(rec, map_location="cpu")
        ts = r["tstamps"].numpy()
        run["n_keyframes"] = int(len(ts))
        run["last_kf_frac"] = float(ts.max()) / (len(fed) - 1)
    input_hw = input_frames(len(fed))
    if xy is not None:
        topdown(xy)

    pc = json.loads((TD / "intervention" / "pixel_check.json").read_text(encoding="utf-8"))
    n_id = sum(r["max_abs_diff"] == 0 for r in pc)
    peak_frac = (run["peak_reserved_mb"] / run["vram_total_mb"]
                 if run["peak_reserved_mb"] is not None and run["vram_total_mb"] else None)
    ref = json.loads((ROOT / "results" / "T-012" / "rgbd_dataset_freiburg3_long_office_household_r0" / "run.json")
                     .read_text(encoding="utf-8"))
    summary = {
        "cam1_half": {"status": run["status"], "n_ok": int(run["status"] == "ok"),
                      "n_failed": int(run["status"] == "failed"), "n_oom": int(run["status"] == "oom")},
        "n_images_folder": len(names), "n_frames_planned_fed": len(fed),
        "data_span_s": (int(names[-1][:-4]) - int(names[0][:-4])) / 1e9,
        "input_image_hw": input_hw,
        "peak_reserved_frac_vram": peak_frac,
        "pixel_check_identical": f"{n_id}/{len(pc)}",
        "criteria": {
            "pixels_identical": n_id == len(pc),
            "status_ok": run["status"] == "ok",
            "one_finite_pose_per_fed_frame": (run["n_nonfinite"] == 0 and tum.exists()
                                              and len(np.loadtxt(tum).reshape(-1, 8)) == len(fed)),
            "n_keyframes_ge_10": run["n_keyframes"] is not None and run["n_keyframes"] >= 10,
            "last_kf_frac_ge_0.9": run["last_kf_frac"] is not None and run["last_kf_frac"] >= 0.9,
            "peak_reserved_le_0.9_vram": peak_frac is not None and peak_frac <= 0.9,
        },
        "reference_T012_same_image_size": {
            "run": "results/T-012/rgbd_dataset_freiburg3_long_office_household_r0",
            "image_size": ref.get("args", {}).get("image_size"),
            "track_peak_reserved_mb": ref["memory"]["phases"]["track"]["peak_reserved_mb"]},
    }
    import shutil
    summary["environment"] = {
        "c_drive_free_bytes_at_eval": shutil.disk_usage("C:\\").free,
        # observed with PowerShell (Win32_OperatingSystem / Win32_PageFileUsage) right after the run, 2026-12-09
        "commit_free_mb_after_run": 5617, "commit_total_mb": 41395, "pagefile_c_allocated_mb": 9205,
        "note": "C: drive full (0 bytes free) during the run; page file lives on C: and cannot grow",
    }
    if "oom_message" in run:
        summary["oom_gpu_free_gib"] = run["oom_message"]["gpu_free_gib"]
        summary["oom_tried_to_allocate_mib"] = run["oom_message"]["tried_to_allocate_mib"]
        summary["oom_allocated_by_pytorch_gib"] = run["oom_message"]["allocated_by_pytorch_gib"]
    metrics = {
        "ticket": T, "method": "droid_slam_mono",
        "eval_cmd": ("python scripts/T-022_run_demo_nufr.py isec_1st_floor_cam1_half (official demo.py flow, all "
                     "demo.py defaults incl. stride 3, calib configs/T-022_nufr_isec_cam1.txt); "
                     "python scripts/T-022_eval.py (no ground truth: no ATE)"),
        "runs": [run],
        "pixel_check": {"n": len(pc), "n_identical": n_id, "file": f"research/tickets/{T}/intervention/pixel_check.json"},
        "summary": summary,
    }
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: run[k] for k in ("status", "wall_s", "n_keyframes", "peak_reserved_mb")}), flush=True)


if __name__ == "__main__":
    main()
