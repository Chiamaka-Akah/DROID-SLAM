"""T-027: figures + metrics.json from results/T-027 (CPU only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "T-027"
TD = ROOT / "research" / "tickets" / "T-027"
ZLO, ZHI = -0.5, 1.0


def main():
    st = json.loads((RES / "stats.json").read_text(encoding="utf-8"))
    ref = np.load(RES / "lidar_ref.npy")
    mp = np.asarray(o3d.io.read_point_cloud(str(RES / "ref_map.ply")).points)
    (TD / "figures").mkdir(parents=True, exist_ok=True)
    (TD / "intervention").mkdir(parents=True, exist_ok=True)

    # figure 1: top view of the reference map
    m = mp[(mp[:, 2] >= ZLO) & (mp[:, 2] <= ZHI)]
    p = ref[:, :3, 3]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(m[:, 0], m[:, 1], s=0.05, c="0.6", linewidths=0, rasterized=True)
    ax.plot(p[:, 0], p[:, 1], c="tab:red", lw=1.2, label="lidar reference trajectory")
    ax.scatter(p[0, 0], p[0, 1], c="tab:green", s=40, zorder=5, label="start")
    ax.scatter(p[-1, 0], p[-1, 1], c="black", marker="x", s=40, zorder=6, label="end")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("ISEC 1st floor: lidar reference map (top view)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(TD / "figures" / "ref_map_topdown.png", dpi=150)
    plt.close(fig)

    # figure 2: loop overlay, first scan vs last scan after ICP
    L = json.loads((RES / "loop_icp.json").read_text(encoding="utf-8"))
    z = np.load(RES / "loop_scans.npz")
    T = np.array(L["T"], float)
    a = z["first"].astype(np.float64)
    b = z["last"].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    fig, ax = plt.subplots(figsize=(7, 7))
    for q, col, lab in ((a, "tab:blue", "first scan"), (b, "tab:orange", "last scan (after ICP)")):
        q = q[(q[:, 2] >= ZLO) & (q[:, 2] <= ZHI) & (np.abs(q[:, 0]) <= 15) & (np.abs(q[:, 1]) <= 15)]
        ax.scatter(q[:, 0], q[:, 1], s=0.3, c=col, linewidths=0, label=lab, rasterized=True)
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Loop check: first vs last scan after ICP")
    ax.legend(loc="upper right", markerscale=15, fontsize=8)
    fig.tight_layout()
    fig.savefig(TD / "intervention" / "loop_icp_overlay.png", dpi=150)
    plt.close(fig)

    keys = ["n_scans", "path_length_m", "odom_end_drift_m", "odom_end_drift_deg", "odom_end_drift_pct", "loop_fitness",
            "loop_inlier_rmse_m", "closure_err_m", "closure_err_deg", "max_edge_change_m", "n_map_points",
            "fed_frames_inside_frac", "wall_s"]
    run = {"condition": "lidar_ref", "run": 0, "status": "ok", "dir": "results/T-027"}
    run.update({k: st[k] for k in keys})
    summ = {k: st[k] for k in keys if k not in ("wall_s",)}
    summ.update({k: st[k] for k in ("path_length_odom_m", "n_fed_frames", "bag_minus_header_median_s",
                                     "bag_minus_header_min_s", "bag_minus_header_max_s", "max_point_t_median_s",
                                     "max_point_t_min_s", "max_point_t_max_s", "pose_minus_bag_min_s",
                                     "pose_minus_bag_max_s", "odom_wall_s", "wall_s", "kiss_icp_version",
                                     "open3d_version")})
    summ["drift_limit_m"] = 0.01 * st["path_length_m"]
    summ["n_map_points_in_height_band"] = int(len(m))
    met = {"ticket": "T-027", "method": "kiss_icp_1.3.0_default + open3d pose graph (1 loop edge)",
           "eval_cmd": "python scripts/T-027_lidar_ref.py; python scripts/T-027_eval.py "
                       "(KISS-ICP default odometry, first/last point-to-plane ICP, open3d LM pose graph)",
           "runs": [run], "summary": {"lidar_ref": summ}}
    (TD / "metrics.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
    print(json.dumps(met, indent=2))


if __name__ == "__main__":
    main()
