"""T-025 step 1: extract NUFR-M3F ISEC 1st_floor cam1 from the 5 bags in data/nufr_m3f/isec_1st_floor/ (read only).

  extract: reads topic /camera_array/cam1/image_raw (sensor_msgs/Image, bgr8, 720x540) from the 5 bags in order and
           writes every message unchanged as a lossless PNG data/nufr_m3f/isec_1st_floor/cam1/<header.stamp ns>.png
           (no undistortion, no resize, no colour conversion: the bgr8 buffer goes to cv2.imwrite as BGR), plus
           data/nufr_m3f/isec_1st_floor/times_cam1.txt (one ns stamp per line, sorted, = file names) and
           results/T-025/extraction.json (per bag counts, encodings, sizes).
  verify:  the checks of the ticket (= acceptance group "extraction"): frame count == cam1 messages in the 5 bag
           indexes and >= 2400; stamps strictly increasing, span >= 120 s, max gap <= 0.2 s; times_cam1.txt
           consistent; all 1277 stamps of the T-022 folder present and 20 evenly sampled frames pixel-identical
           (T-022 folder read only). Writes research/tickets/T-025/intervention/extraction_check.json; exit 1 if any
           check fails.
CPU only, no GPU.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(r"D:\Robotics\DroidSLAM")
SEQ = ROOT / "data" / "nufr_m3f" / "isec_1st_floor"
OUTDIR = SEQ / "cam1"
TIMES = SEQ / "times_cam1.txt"
RES = ROOT / "results" / "T-025"
TD = ROOT / "research" / "tickets" / "T-025"
T022_DIR = Path(r"D:\Robotics\Droid-SLAM-deprated\data\derived\nufr_m3f\isec_1st_floor_s0\cam1")
BAGS = ["2023-03-14-12-04-57_16b.bag", "2023-03-14-12-05-29_17.bag", "2023-03-14-12-06-01_18.bag",
        "2023-03-14-12-06-32_19.bag", "2023-03-14-12-07-04_20.bag"]
TOPIC = "/camera_array/cam1/image_raw"
MIN_FRAMES, MIN_SPAN_S, MAX_GAP_S, N_PIX = 2400, 120.0, 0.2, 20


def index_counts():
    out = {}
    for b in BAGS:
        with Reader(SEQ / b) as rd:
            out[b] = int(sum(len(rd.indexes[x.id]) for x in rd.connections if x.topic == TOPIC))
    return out


def extract():
    OUTDIR.mkdir(parents=True, exist_ok=False)  # fresh folder only; nothing is overwritten
    RES.mkdir(parents=True, exist_ok=True)
    ts = get_typestore(Stores.ROS1_NOETIC)
    pool = ThreadPoolExecutor(max_workers=8)
    futs, stamps, per_bag = [], [], {}
    t0 = time.time()
    for b in BAGS:
        n, encs, shapes = 0, set(), set()
        with Reader(SEQ / b) as rd:
            conns = [x for x in rd.connections if x.topic == TOPIC]
            for conn, _t, raw in rd.messages(connections=conns):
                msg = ts.deserialize_ros1(raw, conn.msgtype)
                if msg.encoding != "bgr8":
                    raise ValueError(f"{b}: unexpected encoding {msg.encoding}")
                h, w, step = int(msg.height), int(msg.width), int(msg.step)
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, step)[:, : w * 3].reshape(h, w, 3).copy()
                ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                stamps.append(ns)
                encs.add(msg.encoding)
                shapes.add((h, w, step))
                futs.append(pool.submit(cv2.imwrite, str(OUTDIR / f"{ns}.png"), img))
                if len(futs) > 64:
                    for f in futs:
                        if f.done() and not f.result():
                            raise IOError("cv2.imwrite returned False")
                    futs = [f for f in futs if not f.done()]
                n += 1
        per_bag[b] = {"n_frames": n, "encodings": sorted(encs), "shapes_hws": sorted(shapes)}
        print(f"{b}: {n} frames, {time.time() - t0:.1f} s", flush=True)
    pool.shutdown(wait=True)
    for f in futs:
        if not f.result():
            raise IOError("cv2.imwrite returned False")
    s = sorted(stamps)
    TIMES.write_text("\n".join(str(v) for v in s) + "\n", encoding="utf-8")
    rec = {"bags": BAGS, "topic": TOPIC, "per_bag": per_bag, "n_messages": len(stamps),
           "n_unique_stamps": len(set(stamps)), "extract_s": round(time.time() - t0, 1)}
    (RES / "extraction.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec), flush=True)


def verify():
    names = sorted(p.name for p in OUTDIR.iterdir())
    ns = np.array([int(n[:-4]) for n in names if n.endswith(".png")], dtype=np.int64)
    d = np.diff(ns)
    idx = index_counts()
    tl = [int(x) for x in TIMES.read_text(encoding="utf-8").split()]
    old = sorted(p.name for p in T022_DIR.iterdir())
    both = sorted(set(old) & set(names))
    pick = [both[int(i)] for i in np.linspace(0, len(both) - 1, N_PIX)] if both else []
    same = [bool((cv2.imread(str(OUTDIR / n)) == cv2.imread(str(T022_DIR / n))).all()) for n in pick]
    span = float(ns[-1] - ns[0]) / 1e9
    gap = float(d.max()) / 1e9
    chk = {
        "n_frames": len(names), "n_png": int(len(ns)), "n_index_total": int(sum(idx.values())), "index_counts": idx,
        "span_s": span, "max_gap_s": gap, "median_gap_s": float(np.median(d)) / 1e9,
        "first_ns": int(ns[0]), "last_ns": int(ns[-1]),
        "n_t022": len(old), "n_t022_present": len(both), "pixel_sample": pick, "pixel_identical": same,
        "checks": {
            "count_eq_index_and_ge_2400": len(ns) == len(names) == sum(idx.values()) and len(names) >= MIN_FRAMES,
            "strictly_increasing": bool((d > 0).all()),
            "span_ge_120s": span >= MIN_SPAN_S, "max_gap_le_0.2s": gap <= MAX_GAP_S,
            "times_txt_consistent": tl == ns.tolist(),
            "t022_all_1277_present": len(both) == len(old) == 1277,
            "t022_20_pixel_identical": len(same) == N_PIX and all(same)},
    }
    chk["all_ok"] = all(chk["checks"].values())
    (TD / "intervention").mkdir(parents=True, exist_ok=True)
    (TD / "intervention" / "extraction_check.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(json.dumps({k: chk[k] for k in ("n_frames", "n_index_total", "span_s", "max_gap_s", "checks", "all_ok")},
                     indent=1), flush=True)
    sys.exit(0 if chk["all_ok"] else 1)


if __name__ == "__main__":
    {"extract": extract, "verify": verify}[sys.argv[1]]()
