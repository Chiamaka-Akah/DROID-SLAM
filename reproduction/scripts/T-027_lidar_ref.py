"""T-027: lidar reference trajectory + reference map for NUFR-M3F ISEC 1st_floor.
KISS-ICP 1.3.0 default odometry on /ouster/points, one first/last loop ICP edge, open3d pose graph, 0.05 m map.
CPU only. Writes results/T-027/."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

import kiss_icp
from kiss_icp.config import load_config
from kiss_icp.datasets.rosbag import RosbagDataset
from kiss_icp.kiss_icp import KissICP
from kiss_icp.tools.point_cloud2 import read_point_cloud

ROOT = Path(__file__).resolve().parents[1]
SEQ = ROOT / "data" / "nufr_m3f" / "isec_1st_floor"
OUT = ROOT / "results" / "T-027"
TOPIC = "/ouster/points"
SCAN_VOX, LOOP_VOX, MAP_VOX, SELF_R = 0.05, 0.1, 0.05, 1.0


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R.T, -R.T @ t
    return out


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def vox(p, v):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(p, np.float64)))
    return np.asarray(pc.voxel_down_sample(v).points)


def write_tum(path, tns, P):
    q = Rotation.from_matrix(P[:, :3, :3]).as_quat()  # x y z w
    with open(path, "w", encoding="utf-8") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for ns, T, qq in zip(tns, P, q):
            ns = int(ns)
            f.write(f"{ns // 10**9}.{ns % 10**9:09d} " + " ".join(f"{x:.9f}" for x in T[:3, 3]) + " "
                    + " ".join(f"{x:.9f}" for x in qq) + "\n")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("kiss_icp", kiss_icp.__version__, "open3d", o3d.__version__, flush=True)

    # 1. read point clouds (loop modelled on RosbagDataset.__getitem__)
    ds = RosbagDataset(SEQ, topic=TOPIC)
    n = len(ds)
    print("n_scans", n, flush=True)

    # 2. odometry, KISS-ICP defaults
    cfg = load_config(None)
    (OUT / "kiss_config.json").write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
    odo = KissICP(config=cfg)
    poses, tns, bag_ns, hdr_ns, scans = [], [], [], [], []
    first_full = last_full = None
    for i in range(n):
        connection, timestamp, rawdata = next(ds.msgs)
        msg = ds.bag.deserialize(rawdata, connection.msgtype)
        pts, ts = read_point_cloud(msg)
        h = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
        frame, _ = odo.register_frame(pts, ts)
        poses.append(np.array(odo.last_pose, np.float64))
        tns.append(h + int(ts.max()))
        bag_ns.append(int(timestamp))
        hdr_ns.append(h)
        frame = np.asarray(frame, np.float64)
        scans.append(vox(frame, SCAN_VOX).astype(np.float32))
        if i == 0:
            first_full = frame.copy()
        if i == n - 1:
            last_full = frame.copy()
        if i % 100 == 0:
            print(f"scan {i}/{n} pts {len(pts)} t={time.time() - t0:.1f}s", flush=True)
    odom = np.stack(poses)
    tns = np.array(tns, np.int64)
    bag_ns, hdr_ns = np.array(bag_ns, np.int64), np.array(hdr_ns, np.int64)
    assert np.isfinite(odom).all()
    t_odo = time.time() - t0
    print(f"odometry done {t_odo:.1f}s", flush=True)

    # 3. loop ICP first <-> last
    first, last = vox(first_full, LOOP_VOX), vox(last_full, LOOP_VOX)
    np.savez(OUT / "loop_scans.npz", first=first.astype(np.float32), last=last.astype(np.float32))
    z = np.load(OUT / "loop_scans.npz")  # use exactly the saved (float32) scans
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(z["first"].astype(np.float64)))
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(z["last"].astype(np.float64)))
    tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.3, max_nn=30))
    init = inv(odom[0]) @ odom[-1]
    Tk = init.copy()
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    r = None
    for d in (1.0, 0.2):
        r = o3d.pipelines.registration.registration_icp(src, tgt, d, Tk, est, crit)
        Tk = np.array(r.transformation)
        print(f"loop icp d={d}: fitness {r.fitness:.4f} rmse {r.inlier_rmse:.4f}", flush=True)
    T = Tk
    loop = {"init": init.tolist(), "T": T.tolist(), "fitness": float(r.fitness), "inlier_rmse": float(r.inlier_rmse),
            "max_corr_m": [1.0, 0.2], "max_iteration": 100, "voxel_m": LOOP_VOX, "normal_radius_m": 0.3,
            "normal_max_nn": 30}
    (OUT / "loop_icp.json").write_text(json.dumps(loop, indent=2), encoding="utf-8")
    D = inv(T) @ init
    drift_m, drift_deg = float(np.linalg.norm(D[:3, 3])), rot_deg(D[:3, :3])

    # 4. pose graph
    pg = o3d.pipelines.registration.PoseGraph()
    for P in odom:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(P))
    I6 = np.eye(6)
    for i in range(n - 1):
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(i, i + 1, inv(odom[i + 1]) @ odom[i], I6,
                                                                  uncertain=False))
    pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(n - 1, 0, T, I6, uncertain=False))
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Debug)
    o3d.pipelines.registration.global_optimization(
        pg, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        o3d.pipelines.registration.GlobalOptimizationOption(max_correspondence_distance=0.2,
                                                            edge_prune_threshold=0.25, reference_node=0))
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Warning)
    ref = np.stack([np.array(nd.pose, np.float64) for nd in pg.nodes])
    n_edges_after = len(pg.edges)
    np.save(OUT / "lidar_ref.npy", ref)
    np.save(OUT / "lidar_odom.npy", odom)
    write_tum(OUT / "lidar_ref.tum", tns, ref)
    write_tum(OUT / "lidar_odom.tum", tns, odom)
    (OUT / "lidar_times_ns.txt").write_text("\n".join(str(int(x)) for x in tns) + "\n", encoding="utf-8")
    E = inv(T) @ (inv(ref[0]) @ ref[-1])
    close_m, close_deg = float(np.linalg.norm(E[:3, 3])), rot_deg(E[:3, :3])
    rel_o = np.stack([inv(odom[i + 1]) @ odom[i] for i in range(n - 1)])
    rel_f = np.stack([inv(ref[i + 1]) @ ref[i] for i in range(n - 1)])
    edge_m = float(np.linalg.norm(rel_o[:, :3, 3] - rel_f[:, :3, 3], axis=1).max())
    path_len = float(np.linalg.norm(np.diff(ref[:, :3, 3], axis=0), axis=1).sum())
    path_len_odom = float(np.linalg.norm(np.diff(odom[:, :3, 3], axis=0), axis=1).sum())

    # 5. reference map
    acc = []
    chunk = []
    for i, (P, s) in enumerate(zip(ref, scans)):
        s = s.astype(np.float64)
        s = s[np.linalg.norm(s, axis=1) > SELF_R]
        chunk.append(s @ P[:3, :3].T + P[:3, 3])
        if len(chunk) == 50 or i == n - 1:
            acc.append(vox(np.concatenate(chunk), MAP_VOX))
            chunk = []
    mp = vox(np.concatenate(acc), MAP_VOX)
    o3d.io.write_point_cloud(str(OUT / "ref_map.ply"), o3d.geometry.PointCloud(o3d.utility.Vector3dVector(mp)))

    # 6. stats
    cam = np.array([int(p.stem) for p in sorted((SEQ / "cam1").glob("*.png"))][::3], np.int64)
    inside = float(((cam >= tns[0]) & (cam <= tns[-1])).mean())
    bh = (bag_ns - hdr_ns) / 1e9
    pt_span = (tns - hdr_ns) / 1e9
    st = {"n_scans": int(n), "path_length_m": path_len, "path_length_odom_m": path_len_odom,
          "odom_end_drift_m": drift_m, "odom_end_drift_deg": drift_deg,
          "odom_end_drift_pct": 100 * drift_m / path_len, "loop_fitness": float(r.fitness),
          "loop_inlier_rmse_m": float(r.inlier_rmse), "closure_err_m": close_m, "closure_err_deg": close_deg,
          "max_edge_change_m": edge_m, "n_map_points": int(len(mp)), "fed_frames_inside_frac": inside,
          "n_fed_frames": int(len(cam)), "n_pg_edges_after": int(n_edges_after),
          "bag_minus_header_median_s": float(np.median(bh)), "bag_minus_header_min_s": float(bh.min()),
          "bag_minus_header_max_s": float(bh.max()),
          "max_point_t_median_s": float(np.median(pt_span)), "max_point_t_min_s": float(pt_span.min()),
          "max_point_t_max_s": float(pt_span.max()),
          "pose_minus_bag_min_s": float(((tns - bag_ns) / 1e9).min()),
          "pose_minus_bag_max_s": float(((tns - bag_ns) / 1e9).max()),
          "lidar_t0_ns": int(tns[0]), "lidar_t1_ns": int(tns[-1]),
          "odom_wall_s": t_odo, "wall_s": time.time() - t0,
          "kiss_icp_version": kiss_icp.__version__, "open3d_version": o3d.__version__}
    (OUT / "stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(json.dumps(st, indent=2), flush=True)


if __name__ == "__main__":
    sys.exit(main())
