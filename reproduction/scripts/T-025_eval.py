"""T-025 step 5 (no ground truth, same as T-024 step 5 plus loop_gap_ratio): metrics from run.json / traj_est.tum /
reconstruction.pth, extraction numbers from the png folder (+ results/T-025/extraction.json per-bag counts),
commit_memory copied verbatim from intervention/commit_memory.json, figures/trajectory_topdown.png (camera centres on
the first two PCA axes, start and end marked) and intervention/first_last_frames.jpg (first and last fed frame side
by side). Read only on data/ and results/. CPU only.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-025"
TD = ROOT / "research" / "tickets" / T
RUN = ROOT / "results" / T / "isec_1st_floor_cam1_r0"
IMAGEDIR = ROOT / "data" / "nufr_m3f" / "isec_1st_floor" / "cam1"
STRIDE = 3  # demo.py default (the run's args are checked against demo.py by the acceptance script)
KF_BUFFER = 512  # demo.py default --buffer


def traj_stats(a):
    c = a[:, 1:4]
    path = float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    gap = float(np.linalg.norm(c[-1] - c[0])) / path if path > 0 else float("nan")
    x = c - c.mean(0)
    _u, s, vt = np.linalg.svd(x, full_matrices=False)
    planarity = float(s[2] / s[0])
    return path, planarity, gap, x @ vt[:2].T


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
    ax.set_title("NUFR-M3F ISEC 1st floor, cam1, full sequence: top view", fontsize=11)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    (TD / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(TD / "figures" / "trajectory_topdown.png", dpi=150)
    plt.close(fig)


def first_last(first, last):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, name, label in zip(axs, (first, last), ("first", "last")):
        ax.imshow(cv2.cvtColor(cv2.imread(str(IMAGEDIR / name)), cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=14)
        ax.axis("off")
    fig.tight_layout()
    (TD / "intervention").mkdir(parents=True, exist_ok=True)
    fig.savefig(TD / "intervention" / "first_last_frames.jpg", dpi=110, pil_kwargs={"quality": 85})
    plt.close(fig)


def commit_trend(rj):
    """Commit free over the run (record only): samples from 10 s after the run start to the run end."""
    b = json.loads((ROOT / "results" / T / "commit_before.json").read_text(encoding="utf-8"))
    a = np.loadtxt(ROOT / "results" / T / "commit_samples.csv", delimiter=",", skiprows=1).reshape(-1, 4)
    t = a[:, 0] - b["t"]
    v = a[:, 1]
    win = (t >= 10.0) & (t <= float(rj.get("wall_s") or t.max()))
    if win.sum() < 4:
        return None
    tw, vw = t[win], v[win]
    slope = float(np.polyfit(tw, vw, 1)[0])
    k = max(1, len(tw) // 10)
    return {"window_s": [float(tw[0]), float(tw[-1])], "n": int(win.sum()),
            "first10pct_mean_mb": float(vw[:k].mean()), "last10pct_mean_mb": float(vw[-k:].mean()),
            "min_mb": float(vw.min()), "max_mb": float(vw.max()), "slope_mb_per_s": slope,
            "t_min_s": float(tw[int(np.argmin(vw))]),
            "startup_drop_mb": float(b["before_commit_free_mb"] - vw[:k].mean()),
            "drop_first_to_last10pct_mb": float(vw[:k].mean() - vw[-k:].mean())}


def main():
    rj = json.loads((RUN / "run.json").read_text(encoding="utf-8"))
    names = sorted(os.listdir(IMAGEDIR))
    fed = names[::STRIDE]
    mem = rj.get("memory", {}) or {}
    timing = rj.get("timing", {}) or {}
    run = {"condition": "cam1_full", "run": 0, "status": rj["status"], "dir": f"results/{T}/{RUN.name}",
           "exit_code": rj.get("exit_code"), "wall_s": rj.get("wall_s"), "track_s": timing.get("track_s"),
           "fps": None, "n_frames_total": len(names), "n_frames_fed": rj.get("n_frames_fed"),
           "n_keyframes": None, "last_kf_frac": None,
           "peak_reserved_mb": mem.get("peak_reserved_mb"), "vram_total_mb": mem.get("vram_total_mb"),
           "n_nonfinite": None, "path_length_units": None, "planarity_ratio": None, "loop_gap_ratio": None}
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
            run["path_length_units"], run["planarity_ratio"], run["loop_gap_ratio"], xy = traj_stats(a)
    if rec.exists():
        import torch
        r = torch.load(rec, map_location="cpu")
        ts = r["tstamps"].numpy()
        run["n_keyframes"] = int(len(ts))
        run["last_kf_frac"] = float(ts.max()) / (len(fed) - 1)
    if xy is not None:
        topdown(xy)
    first_last(fed[0], fed[-1])

    ns = np.array([int(n[:-4]) for n in names], dtype=np.int64)
    ex = json.loads((ROOT / "results" / T / "extraction.json").read_text(encoding="utf-8"))
    extraction = {"n_frames": len(names), "span_s": float(ns[-1] - ns[0]) / 1e9,
                  "max_gap_s": float(np.diff(ns).max()) / 1e9,
                  "per_bag_frames": {b: v["n_frames"] for b, v in ex["per_bag"].items()}}

    cm = json.loads((TD / "intervention" / "commit_memory.json").read_text(encoding="utf-8"))
    peak_frac = (run["peak_reserved_mb"] / run["vram_total_mb"]
                 if run["peak_reserved_mb"] is not None and run["vram_total_mb"] else None)
    nk = run["n_keyframes"]
    summary = {
        "cam1_full": {"status": run["status"], "n_ok": int(run["status"] == "ok"),
                      "n_failed": int(run["status"] == "failed"), "n_oom": int(run["status"] == "oom")},
        "n_images_input": len(names), "n_frames_planned_fed": len(fed), "traj_rows": n_rows,
        "first_fed": fed[0], "last_fed": fed[-1],
        "peak_reserved_frac_vram": peak_frac,
        "commit_free_drop_mb": cm["before_commit_free_mb"] - cm["min_commit_free_mb"],
        "commit_trend_during_run": commit_trend(rj),
        "keyframe_buffer": KF_BUFFER,
        "keyframes_frac_buffer": (nk / KF_BUFFER) if nk is not None else None,
        "criteria": {
            "extraction_ok": json.loads((TD / "intervention" / "extraction_check.json")
                                        .read_text(encoding="utf-8"))["all_ok"],
            "status_ok": run["status"] == "ok",
            "one_finite_pose_per_fed_frame": (run["n_nonfinite"] == 0 and n_rows == len(fed)),
            "n_keyframes_ge_10": nk is not None and nk >= 10,
            "last_kf_frac_ge_0.9": run["last_kf_frac"] is not None and run["last_kf_frac"] >= 0.9,
            "peak_reserved_le_0.9_vram": peak_frac is not None and peak_frac <= 0.9,
        },
        "flags": {"n_keyframes_gt_355": nk is not None and nk > 355,
                  "n_keyframes_near_512": nk is not None and nk >= 0.9 * KF_BUFFER},
    }
    for k in ("load_s", "terminate_s", "save_s"):
        summary[k] = timing.get(k)
    summary["phase_peak_reserved_mb"] = {k: v.get("peak_reserved_mb") for k, v in (mem.get("phases") or {}).items()}
    # T-024 (first 300 frames of the same camera) for comparison, copied from its metrics.json.
    m24 = json.loads((ROOT / "research" / "tickets" / "T-024" / "metrics.json").read_text(encoding="utf-8"))
    r24 = m24["runs"][0]
    summary["reference_T024"] = {k: r24[k] for k in ("n_frames_fed", "n_keyframes", "peak_reserved_mb", "fps")}
    summary["reference_T024"]["commit_free_drop_mb"] = m24["summary"]["commit_free_drop_mb"]
    metrics = {
        "ticket": T, "method": "droid_slam_mono",
        "eval_cmd": ("python scripts/T-025_extract.py extract|verify (cam1 of the 5 bags); "
                     "python scripts/T-025_run_demo_nufr.py isec_1st_floor_cam1 (official demo.py flow, all "
                     "demo.py defaults incl. stride 3, calib configs/T-022_nufr_isec_cam1.txt, full cam1 folder); "
                     "python scripts/T-025_eval.py (no ground truth: no ATE)"),
        "runs": [run],
        "extraction": extraction,
        "commit_memory": cm,
        "summary": summary,
    }
    with open(TD / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: run[k] for k in ("status", "wall_s", "n_keyframes", "last_kf_frac", "peak_reserved_mb",
                                          "loop_gap_ratio")}), flush=True)
    print(json.dumps(summary["commit_trend_during_run"]), flush=True)


if __name__ == "__main__":
    main()
