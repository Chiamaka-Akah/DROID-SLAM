"""T-024 step 5 (no ground truth, same as T-022 step 5): metrics from run.json / traj_est.tum / reconstruction.pth,
commit_memory copied verbatim from intervention/commit_memory.json, and figures/trajectory_topdown.png
(camera centres on the first two PCA axes, start and end marked). Read only on results/. CPU only.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-024"
TD = ROOT / "research" / "tickets" / T
RUN = ROOT / "results" / T / "isec_1st_floor_cam1_first300_r0"
IMAGEDIR = ROOT / "results" / T / "input" / "cam1_first300"
STRIDE = 3  # demo.py default (the run's args are checked against demo.py by the acceptance script)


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
    ax.set_title("NUFR-M3F ISEC 1st floor, cam1, first 300 frames: top view", fontsize=11)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    (TD / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(TD / "figures" / "trajectory_topdown.png", dpi=150)
    plt.close(fig)


def main():
    rj = json.loads((RUN / "run.json").read_text(encoding="utf-8"))
    names = sorted(os.listdir(IMAGEDIR))
    fed = names[::STRIDE]
    mem = rj.get("memory", {}) or {}
    timing = rj.get("timing", {}) or {}
    run = {"condition": "cam1_first300", "run": 0, "status": rj["status"], "dir": f"results/{T}/{RUN.name}",
           "exit_code": rj.get("exit_code"), "wall_s": rj.get("wall_s"), "track_s": timing.get("track_s"),
           "fps": None, "n_frames_total": len(names), "n_frames_fed": rj.get("n_frames_fed"),
           "n_keyframes": None, "last_kf_frac": None,
           "peak_reserved_mb": mem.get("peak_reserved_mb"), "vram_total_mb": mem.get("vram_total_mb"),
           "n_nonfinite": None, "path_length_units": None, "planarity_ratio": None}
    if run["track_s"] and run["n_frames_fed"]:
        run["fps"] = run["n_frames_fed"] / run["track_s"]
    tum = RUN / "traj_est.tum"
    rec = RUN / "reconstruction.pth"
    xy, n_rows = None, None
    if tum.exists():
        a = np.loadtxt(tum).reshape(-1, 8)
        n_rows = len(a)
        run["n_nonfinite"] = int((~np.isfinite(a)).any(axis=1).sum())
        if run["n_nonfinite"] == 0:
            run["path_length_units"], run["planarity_ratio"], xy = traj_stats(a)
    if rec.exists():
        import torch
        r = torch.load(rec, map_location="cpu")
        ts = r["tstamps"].numpy()
        run["n_keyframes"] = int(len(ts))
        run["last_kf_frac"] = float(ts.max()) / (len(fed) - 1)
    if xy is not None:
        topdown(xy)

    cm = json.loads((TD / "intervention" / "commit_memory.json").read_text(encoding="utf-8"))
    peak_frac = (run["peak_reserved_mb"] / run["vram_total_mb"]
                 if run["peak_reserved_mb"] is not None and run["vram_total_mb"] else None)
    summary = {
        "cam1_first300": {"status": run["status"], "n_ok": int(run["status"] == "ok"),
                          "n_failed": int(run["status"] == "failed"), "n_oom": int(run["status"] == "oom")},
        "n_images_input": len(names), "n_frames_planned_fed": len(fed), "traj_rows": n_rows,
        "data_span_s": (int(names[-1][:-4]) - int(names[0][:-4])) / 1e9,
        "peak_reserved_frac_vram": peak_frac,
        "commit_free_drop_mb": cm["before_commit_free_mb"] - cm["min_commit_free_mb"],
        "criteria": {
            "status_ok": run["status"] == "ok",
            "one_finite_pose_per_fed_frame": (run["n_nonfinite"] == 0 and n_rows == len(fed)),
            "n_keyframes_ge_10": run["n_keyframes"] is not None and run["n_keyframes"] >= 10,
            "last_kf_frac_ge_0.9": run["last_kf_frac"] is not None and run["last_kf_frac"] >= 0.9,
            "peak_reserved_le_0.9_vram": peak_frac is not None and peak_frac <= 0.9,
        },
    }
    for k in ("load_s", "terminate_s", "save_s"):
        summary[k] = timing.get(k)
    # T-022 (same data folder, full first half, OOM at init) environment, copied from its metrics.json for comparison.
    # Its commit figure was read after the run with Win32_OperatingSystem, not with GetPerformanceInfo.
    m22 = json.loads((ROOT / "research" / "tickets" / "T-022" / "metrics.json").read_text(encoding="utf-8"))["summary"]
    summary["reference_T022"] = {
        "commit_free_mb_after_run": m22["environment"]["commit_free_mb_after_run"],
        "c_drive_free_bytes_at_eval": m22["environment"]["c_drive_free_bytes_at_eval"],
        "oom_gpu_free_gib": m22["oom_gpu_free_gib"],
        "n_frames_planned_fed": m22["n_frames_planned_fed"]}
    summary["commit_free_drop_minus_T022_free_mb"] = (summary["commit_free_drop_mb"]
                                                      - m22["environment"]["commit_free_mb_after_run"])
    metrics = {
        "ticket": T, "method": "droid_slam_mono",
        "eval_cmd": ("python scripts/T-024_run_demo_nufr.py isec_1st_floor_cam1_first300 (official demo.py flow, all "
                     "demo.py defaults incl. stride 3, calib configs/T-022_nufr_isec_cam1.txt, first 300 cam1 png); "
                     "python scripts/T-024_eval.py (no ground truth: no ATE)"),
        "runs": [run],
        "commit_memory": cm,
        "summary": summary,
    }
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: run[k] for k in ("status", "wall_s", "n_keyframes", "last_kf_frac", "peak_reserved_mb")}),
          flush=True)


if __name__ == "__main__":
    main()
