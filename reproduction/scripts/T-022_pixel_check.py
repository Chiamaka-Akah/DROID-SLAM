"""T-022 step 2: check that the old cam1 png files are the raw bag images (not undistorted).

Takes 10 evenly spaced frames of the cam1 folder (first and last included), finds the /camera_array/cam1/image_raw
message whose header.stamp equals the file name (ns) in the old bags (read only), decodes it as bgr8 and compares
it pixel by pixel with cv2.imread(png). Writes research/tickets/T-022/intervention/pixel_check.json.
"""
import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(r"D:\Robotics\DroidSLAM")
IMAGEDIR = Path(r"D:\Robotics\Droid-SLAM-deprated\data\derived\nufr_m3f\isec_1st_floor_s0\cam1")
BAGDIR = Path(r"D:\Robotics\Droid-SLAM-deprated\data\raw\nufr_m3f\isec_1st_floor")
BAGS = ["2023-03-14-12-04-57_16b.bag", "2023-03-14-12-05-29_17.bag", "2023-03-14-12-06-01_18.bag"]
TOPIC = "/camera_array/cam1/image_raw"
OUT = ROOT / "research" / "tickets" / "T-022" / "intervention" / "pixel_check.json"
N = 10


def to_bgr8(msg):
    """Decode a sensor_msgs/Image to an HxWx3 uint8 BGR array (cv_bridge 'bgr8' semantics for 8-bit encodings)."""
    h, w, step, enc = msg.height, msg.width, msg.step, msg.encoding
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if enc in ("bgr8", "rgb8"):
        img = buf.reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return img.copy() if enc == "bgr8" else img[:, :, ::-1].copy()
    if enc in ("mono8", "8UC1"):
        return cv2.cvtColor(buf.reshape(h, step)[:, :w], cv2.COLOR_GRAY2BGR)
    if enc in ("bgra8", "rgba8"):
        img = buf.reshape(h, step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR if enc == "bgra8" else cv2.COLOR_RGBA2BGR)
    bayer = {"bayer_rggb8": cv2.COLOR_BayerRG2BGR, "bayer_bggr8": cv2.COLOR_BayerBG2BGR,
             "bayer_gbrg8": cv2.COLOR_BayerGB2BGR, "bayer_grbg8": cv2.COLOR_BayerGR2BGR}
    if enc in bayer:
        return cv2.cvtColor(buf.reshape(h, step)[:, :w], bayer[enc])
    raise ValueError(f"unsupported encoding {enc}")


def main():
    t0 = time.time()
    names = sorted(p.name for p in IMAGEDIR.iterdir())
    idx = np.linspace(0, len(names) - 1, N).round().astype(int).tolist()
    want = {int(names[i][:-4]): names[i] for i in idx}
    ts = get_typestore(Stores.ROS1_NOETIC)
    found = {}
    meta = {}
    for bag in BAGS:
        with Reader(BAGDIR / bag) as rd:
            conns = [c for c in rd.connections if c.topic == TOPIC]
            for conn, _t, raw in rd.messages(connections=conns):
                # std_msgs/Header at the start: uint32 seq, uint32 sec, uint32 nsec
                _seq, sec, nsec = struct.unpack_from("<III", raw, 0)
                stamp = sec * 10**9 + nsec
                if stamp in want and stamp not in found:
                    msg = ts.deserialize_ros1(raw, conn.msgtype)
                    found[stamp] = (bag, to_bgr8(msg))
                    meta[stamp] = {"encoding": msg.encoding, "height": int(msg.height), "width": int(msg.width)}
        print(f"{bag}: found {len(found)}/{len(want)} after {time.time() - t0:.1f} s", flush=True)
        if len(found) == len(want):
            break
    rows = []
    for i in idx:
        name = names[i]
        stamp = int(name[:-4])
        png = cv2.imread(str(IMAGEDIR / name))
        row = {"name": name, "index": i, "bag": None, "max_abs_diff": None}
        if stamp in found:
            bag, img = found[stamp]
            row["bag"] = bag
            row.update(meta[stamp])
            if png is not None and png.shape == img.shape:
                row["max_abs_diff"] = int(np.abs(png.astype(np.int16) - img.astype(np.int16)).max())
            else:
                row["shape_mismatch"] = [None if png is None else list(png.shape), list(img.shape)]
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    n_id = sum(r["max_abs_diff"] == 0 for r in rows)
    print(f"identical {n_id}/{len(rows)} wall {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
