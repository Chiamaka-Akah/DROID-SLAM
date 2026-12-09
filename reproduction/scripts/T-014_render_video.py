"""T-014: map-building video of TUM fr3_long_office_household from the saved T-011 reconstruction (no SLAM re-run).

Build phase: fixed T-011 view b; keyframe k shown for FRAMES_PER_KF frames with all T-011 points of idx <= k (the
points npz is sorted by idx, so this is a prefix), grey camera frustums for every 3rd keyframe 0..k, the current
keyframe as a red frustum (scale 0.03) and an orange polyline through the camera centres 0..k.
Orbit phase: all points and frustums, eye rotated 360 deg about the up axis through the view-b centre (same elevation
and distance as view b).
Rendering as scripts/T-011_render.py: Open3D Visualizer (visible=False), official misc/renderoption.json.
Note: reconstruction.pth holds the final (post global BA) poses / depths; the video shows the final map in keyframe
order, not the online estimates.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
sys.path.insert(0, str(DROID))
sys.path.append(str(DROID / "droid_slam"))

import cv2  # noqa: E402
import open3d as o3d  # noqa: E402
from lietorch import SE3  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from visualization import create_camera_actor  # noqa: E402

T = "T-014"
SEQ = "rgbd_dataset_freiburg3_long_office_household"
SRC = ROOT / "results" / "T-011"
FIG = ROOT / "research" / "tickets" / T / "figures"
OUTD = ROOT / "results" / T
VIEW_JSON = ROOT / "research" / "tickets" / "T-011" / "intervention" / "recon_check_fr3_long_office.json"
VIEW_NAME = "F1_fr3_long_office_b.png"
RENDER_JSON = DROID / "misc" / "renderoption.json"
W, H, FPS = 1920, 1080, 30
FRAMES_PER_KF, ORBIT_FRAMES = 6, 180
CAM_EVERY, CAM_SCALE, CUR_SCALE = 3, 0.02, 0.03
GREY, RED, ORANGE = (0.5, 0.5, 0.5), (0.9, 0.1, 0.1), (1.0, 0.55, 0.0)
# ticket title uses U+00B7; acceptance requires ASCII text, so an ASCII hyphen is used instead
TITLE = "DROID-SLAM - TUM fr3/long_office_household"
COUNTER = "Keyframe {k} / {n}"
STRIP_KFS = [1, 34, 67, 100]   # 1-based keyframe numbers
# imageio-ffmpeg is not installed in env droid; its bundled ffmpeg binary (imageio-ffmpeg 0.6.0, already present in
# env lerobot-v21) is used as an external encoder: libx264, yuv420p. OpenCV mp4v gave 146.5 MB (> 100 MB limit).
FFMPEG = Path("D:/Softeware/miniconda/envs/lerobot-v21/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe")
CRF = 20


def extrinsic(eye, centre, up):
    z = centre - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ eye
    return E


def rot_about(axis, v, deg):
    a = np.deg2rad(deg)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


def main():
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    view = json.loads(VIEW_JSON.read_text(encoding="utf-8"))["views"][VIEW_NAME]
    eye0, centre, up = (np.array(view[k], dtype=np.float64) for k in ("eye", "centre", "up"))
    f = (H / 2) / np.tan(np.deg2rad(view["vfov_deg"]) / 2)

    z = np.load(SRC / f"{SEQ}_points.npz")
    xyz = z["xyz"].astype(np.float64)
    rgb = z["rgb"].astype(np.float64) / 255.0
    idx = z["idx"].astype(np.int64)
    assert np.all(np.diff(idx) >= 0), "points npz not sorted by keyframe index"
    blob = torch.load(SRC / f"{SEQ}_r0" / "reconstruction.pth")
    pose_mats = SE3(blob["poses"].cuda()).inv().matrix().cpu().numpy().astype(np.float64)   # camera -> world
    n_kf = len(pose_mats)
    assert int(idx.max()) + 1 == n_kf
    cum = np.bincount(idx, minlength=n_kf).cumsum()
    centres = pose_mats[:, :3, 3]

    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 40)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=T, width=W, height=H, visible=False)
    vis.get_render_option().load_from_json(str(RENDER_JSON))
    ctr = vis.get_view_control()

    pcd = o3d.geometry.PointCloud()
    traj = o3d.geometry.LineSet()
    cur = None
    added_pcd = False

    def set_view(E):
        prm = ctr.convert_to_pinhole_camera_parameters()
        prm.intrinsic.set_intrinsics(W, H, f, f, W / 2 - 0.5, H / 2 - 0.5)
        prm.extrinsic = E
        return ctr.convert_from_pinhole_camera_parameters(prm, allow_arbitrary=True)

    def grab(E):
        set_view(E)
        vis.poll_events()
        vis.update_renderer()
        buf = np.asarray(vis.capture_screen_float_buffer(do_render=True))
        return (np.clip(buf, 0, 1) * 255 + 0.5).astype(np.uint8)

    def annotate(img, k1):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((32, 22), TITLE, fill=(30, 30, 30), font=font)
        if k1 is not None:
            s = COUNTER.format(k=k1, n=n_kf)
            bb = dr.textbbox((0, 0), s, font=font)
            dr.text((W - 32 - (bb[2] - bb[0]), H - 30 - (bb[3] - bb[1]) - bb[1]), s, fill=(30, 30, 30), font=font)
        return np.asarray(im)

    vid_path = FIG / "V1_office_mapping.mp4"
    enc = subprocess.Popen([str(FFMPEG), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an",
                            "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", str(CRF), "-preset", "medium",
                            "-movflags", "+faststart", str(vid_path)], stdin=subprocess.PIPE)

    class _W:
        def write(self, rgb):
            enc.stdin.write(np.ascontiguousarray(rgb).tobytes())

        def release(self):
            enc.stdin.close()
            assert enc.wait() == 0, "ffmpeg failed"
    wr = _W()
    frames, strip = [], {}
    E0 = extrinsic(eye0, centre, up)

    # ---- build phase
    for k in range(n_kf):
        n = int(cum[k])
        pcd.points = o3d.utility.Vector3dVector(xyz[:n])
        pcd.colors = o3d.utility.Vector3dVector(rgb[:n])
        if not added_pcd:
            vis.add_geometry(pcd, reset_bounding_box=True)
            added_pcd = True
        else:
            vis.update_geometry(pcd)
        if k % CAM_EVERY == 0:
            a = create_camera_actor(False, scale=CAM_SCALE)
            a.paint_uniform_color(GREY)
            a.transform(pose_mats[k])
            vis.add_geometry(a, reset_bounding_box=False)
        if k >= 1:
            pts = centres[:k + 1]
            new_traj = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(pts),
                                            lines=o3d.utility.Vector2iVector(np.stack([np.arange(k), np.arange(1, k + 1)], 1)))
            new_traj.paint_uniform_color(ORANGE)
            if len(traj.points):
                vis.remove_geometry(traj, reset_bounding_box=False)
            traj = new_traj
            vis.add_geometry(traj, reset_bounding_box=False)
        if cur is not None:
            vis.remove_geometry(cur, reset_bounding_box=False)
        cur = create_camera_actor(False, scale=CUR_SCALE)
        cur.paint_uniform_color(RED)
        cur.transform(pose_mats[k])
        vis.add_geometry(cur, reset_bounding_box=False)

        img = annotate(grab(E0), k + 1)
        if k + 1 in STRIP_KFS:
            strip[k + 1] = img
        for _ in range(FRAMES_PER_KF):
            wr.write(img)
            frames.append({"phase": "build", "kf": k, "n_points": n})
        if k % 10 == 0:
            print(f"build kf {k + 1}/{n_kf} points {n} t={time.time() - t0:.1f}s", flush=True)

    # ---- orbit phase: all points / frustums; the current-keyframe highlight is removed
    if cur is not None:
        vis.remove_geometry(cur, reset_bounding_box=False)
    d0 = eye0 - centre
    blank_check = []
    for i in range(ORBIT_FRAMES):
        eye = centre + rot_about(up, d0, 360.0 * i / ORBIT_FRAMES)
        img = annotate(grab(extrinsic(eye, centre, up)), None)
        wr.write(img)
        frames.append({"phase": "orbit", "kf": n_kf - 1, "n_points": int(cum[-1])})
        if i % 45 == 0:
            blank_check.append(float((img.sum(2) < 3 * 250).mean()))
            print(f"orbit {i}/{ORBIT_FRAMES} t={time.time() - t0:.1f}s", flush=True)
    wr.release()
    vis.destroy_window()
    render_s = time.time() - t0

    # ---- preview strip
    tw, th = W // 4, H // 4
    tiles = [np.asarray(Image.fromarray(strip[k]).resize((tw, th), Image.LANCZOS)) for k in STRIP_KFS]
    Image.fromarray(np.concatenate(tiles, 1)).save(FIG / "V1_office_mapping_strip.png", optimize=True)

    side = {"view": VIEW_NAME,
            "labels": [TITLE, "Keyframe k / 100"],
            "fps": FPS, "size": [W, H], "codec": f"H.264 libx264 yuv420p crf {CRF} (imageio-ffmpeg 0.6.0 bundled ffmpeg binary)",
            "frames_per_keyframe": FRAMES_PER_KF, "orbit_frames": ORBIT_FRAMES,
            "data_sources": [f"results/T-011/{SEQ}_r0/reconstruction.pth", f"results/T-011/{SEQ}_points.npz",
                             "research/tickets/T-011/intervention/recon_check_fr3_long_office.json"],
            "note": "final (post global BA) poses and depths shown in keyframe order, not online estimates",
            "frames": frames}
    (FIG / "V1_office_mapping.json").write_text(json.dumps(side), encoding="utf-8")
    info = {"n_video_frames": len(frames), "duration_s": len(frames) / FPS, "n_points_final": int(cum[-1]),
            "n_keyframes": n_kf, "render_s": round(render_s, 1), "size_mb": round(vid_path.stat().st_size / 2 ** 20, 2),
            "orbit_nonwhite_frac": blank_check}
    (OUTD / "render_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
