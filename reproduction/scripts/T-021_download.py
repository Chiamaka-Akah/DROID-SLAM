"""T-021: download the official NUFR-M3F ISEC 1st_floor Drive folder + ISEC cams_calib.yaml, then check integrity.

Stages (one per call):
  list    -> research/tickets/T-021/intervention/listing.json (+ results/T-021/calib_listing.json)
  fetch   -> link / download every listed file, one at a time; records in results/T-021/fetch_records.json
  verify  -> bag indexes (rosbags, index only) -> intervention/bag_index.json and research/tickets/T-021/metrics.json
The old local folder is read only (hard-link source); nothing under data/ is deleted.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
T = "T-021"
TD = ROOT / "research" / "tickets" / T
IV = TD / "intervention"
RES = ROOT / "results" / T
SEQ = ROOT / "data" / "nufr_m3f" / "isec_1st_floor"
CALIB = ROOT / "data" / "nufr_m3f" / "calib" / "isec_cams_calib.yaml"
OLD = Path(r"D:\Robotics\Droid-SLAM-deprated\data\raw\nufr_m3f\isec_1st_floor")
OLD_BAGS = ["2023-03-14-12-04-57_16b.bag", "2023-03-14-12-05-29_17.bag", "2023-03-14-12-06-01_18.bag"]
FOLDER_URL = "https://drive.google.com/drive/folders/12fcjSrnav_AK1eJKcqtylvWP2Bq5m8sK"
CALIB_ID = "1lxLkwcEMKf5TeIiJWZ2X6-NtqaPyxaO-"
SIZE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
MAX_TOTAL = 50 * 10**9
TOPICS = {"cam1": "/camera_array/cam1/image_raw", "cam3": "/camera_array/cam3/image_raw"}
PROGRESS = ROOT / "logs" / f"{T}.progress"
STOP = ROOT / "logs" / f"{T}.stop"


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


def dump(obj, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, p)


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def short(e):
    """One-line form of a gdown error message."""
    return " ".join(str(e).split())[:300]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def remote_size(file_id):
    """Server size from the response headers of a streamed request; the body is never read."""
    url = SIZE_URL.format(id=file_id)
    hdr = {"Accept-Encoding": "identity", "User-Agent": "Mozilla/5.0"}
    with requests.get(url, stream=True, headers=hdr, timeout=60, allow_redirects=True) as r:
        ct = r.headers.get("Content-Type", "")
        cl = r.headers.get("Content-Length")
        enc = r.headers.get("Content-Encoding", "identity").lower()
        info = {"http": r.status_code, "content_type": ct, "content_length": cl, "content_encoding": enc,
                "content_disposition": r.headers.get("Content-Disposition", "")}
        ok = r.status_code == 200 and "text/html" not in ct.lower() and cl is not None and enc in ("", "identity")
        return (int(cl) if ok else None), info


def stage_list():
    import gdown
    items = gdown.download_folder(url=FOLDER_URL, skip_download=True, quiet=False)
    listing, raw = [], []
    for it in items:
        rp = str(it.path).replace("\\", "/").lstrip("/")
        size, info = None, None
        for attempt in range(2):
            size, info = remote_size(it.id)
            if size is not None:
                break
            log("size request without size", rp, info)
            time.sleep(5)
        listing.append({"name": Path(rp).name, "rel_path": rp, "id": it.id, "remote_bytes": size})
        raw.append({"rel_path": rp, "id": it.id, "headers": info})
        log("listed", rp, it.id, size)
    csize, cinfo = None, None
    for attempt in range(2):
        csize, cinfo = remote_size(CALIB_ID)
        if csize is not None:
            break
        time.sleep(5)
    dump(listing, IV / "listing.json")
    dump({"folder_headers": raw, "calib": {"name": "cams_calib.yaml", "id": CALIB_ID, "remote_bytes": csize,
                                           "headers": cinfo}}, RES / "listing_raw.json")
    total = sum(x["remote_bytes"] or 0 for x in listing)
    n_nosize = sum(x["remote_bytes"] is None for x in listing)
    log(f"files={len(listing)} total_bytes={total} no_size={n_nosize} calib_bytes={csize}")
    if total > MAX_TOTAL:
        log("TOTAL > 50 GB: stop, do not download")
        return 3
    return 0 if n_nosize == 0 and csize is not None else 4


def progress_cb_factory(name):
    state = {"next": 0}

    def cb(done, total):
        if done >= state["next"]:
            log(f"  {name}: {done} / {total}")
            state["next"] = done + 2 * 1024**3
    return cb


def gdl(file_id, dest, name):
    import gdown
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    err = None
    try:
        gdown.download(id=file_id, output=str(dest), resume=True, quiet=True, progress=progress_cb_factory(name))
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    return time.time() - t0, err


def fetch_one(k, it, recs_path, recs):
    name, rp, fid, rb = it["name"], it["rel_path"], it["id"], it["remote_bytes"]
    cond = it.get("condition", "folder")
    dest = CALIB if cond == "calib" else SEQ / rp
    rec = {"condition": cond, "run": k, "name": name, "rel_path": rp, "drive_id": fid, "remote_bytes": rb,
           "local_bytes": None, "action": None, "status": None, "path": str(dest.relative_to(ROOT)).replace("\\", "/"),
           "download_s": 0.0, "attempts": 0, "errors": [], "remote_bytes_source": "listing"}
    if rb is None:
        # listing got an HTML page (quota / confirm) twice; ask the server once more right before handling the file
        rb, info = remote_size(fid)
        rec["remote_bytes"] = rb
        rec["remote_bytes_source"] = "fetch_requery" if rb is not None else "unavailable"
        rec["requery_headers"] = info
        log(f"  {name}: size re-query -> {rb} {info.get('content_type')}")
    old = OLD / name
    if cond == "folder" and name in OLD_BAGS and old.is_file() and old.stat().st_size == rb:
        rec["action"] = "linked"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(old, dest)
        if not os.path.samefile(old, dest):
            rec["errors"].append("dest exists but is not the old file")
    else:
        rec["action"] = "redownloaded" if (cond == "folder" and name in OLD_BAGS) else "downloaded"
        if cond == "folder" and name in OLD_BAGS:
            rec["old_bytes"] = old.stat().st_size if old.is_file() else None
        for attempt in range(2):
            if dest.is_file() and dest.stat().st_size == rb:
                break
            rec["attempts"] += 1
            dt, err = gdl(fid, dest, name)
            rec["download_s"] += dt
            if err:
                rec["errors"].append(err)
                log(f"  download error ({name}, attempt {attempt + 1}): {err}")
            sz = dest.stat().st_size if dest.is_file() else None
            log(f"  {name}: attempt {attempt + 1} took {dt:.1f} s, size={sz}, remote={rb}")
            if sz is not None and sz != rb:
                rec["errors"].append(f"size {sz} != remote {rb} after attempt {attempt + 1}")
                break  # a complete file of the wrong size cannot be replaced without deleting it
    sz = dest.stat().st_size if dest.is_file() else None
    rec["local_bytes"] = sz
    rec["status"] = "ok" if (rb is not None and sz == rb and (rec["action"] != "linked" or os.path.samefile(old, dest))) \
        else "failed"
    recs.append(rec)
    dump(recs, recs_path)
    log(f"[{k}] {cond} {rp}: action={rec['action']} status={rec['status']} bytes={sz}")
    return rec


def stage_fetch():
    listing = load(IV / "listing.json")
    calib = load(RES / "listing_raw.json")["calib"]
    units = [dict(x, condition="folder") for x in listing]
    units.append({"name": calib["name"], "rel_path": calib["name"], "id": calib["id"],
                  "remote_bytes": calib["remote_bytes"], "condition": "calib"})
    total = len(units)
    recs_path = RES / "fetch_records.json"
    recs = []
    t0 = time.time()
    n = 0
    for k, it in enumerate(units):
        if STOP.exists():
            log("stop file found, stopping")
            break
        kk = k if it["condition"] == "folder" else 0
        fetch_one(kk, it, recs_path, recs)
        n += 1
        with open(PROGRESS, "a", encoding="utf-8") as f:
            f.write(f"done={n} total={total}\n")
    log(f"fetch wall {time.time() - t0:.1f} s")
    return 0 if all(r["status"] == "ok" for r in recs) and len(recs) == total else 5


def stage_verify():
    from rosbags.rosbag1 import Reader
    recs = load(RES / "fetch_records.json")
    folder = [r for r in recs if r["condition"] == "folder"]
    bag_index, bags = [], []
    t0 = {k: [] for k in TOPICS}
    t1 = {k: [] for k in TOPICS}
    tot = {k: 0 for k in TOPICS}
    for r in folder:
        if not r["name"].endswith(".bag"):
            continue
        p = ROOT / r["path"]
        entry = {"name": r["name"], "path": r["path"], "index_ok": False}
        b = {"name": r["name"], "index_ok": False, "start_ns": None, "end_ns": None, "n_cam1": None, "n_cam3": None}
        try:
            tic = time.time()
            with Reader(p) as rd:
                topics = {}
                for c in rd.connections:
                    t = topics.setdefault(c.topic, {"msgtype": c.msgtype, "n_msgs": 0})
                    t["n_msgs"] += len(rd.indexes[c.id])
                entry.update({"start_ns": rd.start_time, "end_ns": rd.end_time,
                              "duration_s": (rd.end_time - rd.start_time) / 1e9, "n_msgs": rd.message_count,
                              "topics": dict(sorted(topics.items()))})
                b.update({"start_ns": rd.start_time, "end_ns": rd.end_time})
                for k, topic in TOPICS.items():
                    ts = [e.time for x in rd.connections if x.topic == topic for e in rd.indexes[x.id]]
                    b[f"n_{k}"] = len(ts)
                    tot[k] += len(ts)
                    entry[f"{k}_first_ns"] = min(ts) if ts else None
                    entry[f"{k}_last_ns"] = max(ts) if ts else None
                    if ts:
                        t0[k].append(min(ts))
                        t1[k].append(max(ts))
            entry["index_ok"] = b["index_ok"] = True
            entry["open_s"] = round(time.time() - tic, 3)
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {e}"
        bag_index.append(entry)
        bags.append(b)
        log("index", r["name"], entry.get("index_ok"), b["n_cam1"], b["n_cam3"], entry.get("error", ""))
    dump(bag_index, IV / "bag_index.json")

    seq_files = sorted(rel(p) for p in SEQ.rglob("*") if p.is_file())
    listed = sorted(r["path"] for r in folder)
    dl = [r for r in recs if r["status"] == "ok" and r["action"] in ("downloaded", "redownloaded")]
    dl_bytes = sum(int(r["remote_bytes"]) for r in dl)
    dl_s = sum(r["download_s"] for r in dl)
    failed_attempt_s = sum(r["download_s"] for r in recs if r["status"] != "ok")
    span = {k: ((max(t1[k]) - min(t0[k])) / 1e9 if t0[k] else 0.0) for k in TOPICS}
    summary = {
        "n_files": len(recs),
        "n_ok": sum(r["status"] == "ok" for r in recs),
        "n_failed": sum(r["status"] == "failed" for r in recs),
        "n_linked": sum(r["action"] == "linked" for r in recs),
        "n_downloaded": sum(r["action"] == "downloaded" for r in recs),
        "n_redownloaded": sum(r["action"] == "redownloaded" for r in recs),
        "folder_remote_bytes": sum(int(r["remote_bytes"] or 0) for r in folder),
        "downloaded_bytes": dl_bytes,
        "download_s": round(dl_s, 1),
        "download_mb_per_s": round(dl_bytes / dl_s / 1e6, 4) if dl_s > 0 else 0.0,
        "failed_attempt_s": round(failed_attempt_s, 1),
        "n_cam1": tot["cam1"],
        "n_cam3": tot["cam3"],
        "cam1_span_s": round(span["cam1"], 3),
        "cam3_span_s": round(span["cam3"], 3),
        "n_non_bag_files": sum(not r["name"].endswith(".bag") for r in folder),
        "n_bags": sum(r["name"].endswith(".bag") for r in folder),
        "n_bags_index_ok": sum(b["index_ok"] for b in bags),
        "folder_remote_gb": round(sum(int(r["remote_bytes"] or 0) for r in folder) / 1e9, 2),
        "seq_dir_extra_files": sorted(set(seq_files) - set(listed)),
        "seq_dir_missing_files": sorted(set(listed) - set(seq_files)),
        "mb_definition": "1 MB = 1e6 bytes; download_s = summed gdown wall time of ok downloaded/redownloaded files "
                         "(same files as downloaded_bytes); failed_attempt_s = gdown time spent on failed files",
    }
    keep = ["condition", "run", "name", "rel_path", "drive_id", "remote_bytes", "local_bytes", "action", "status",
            "path", "download_s", "attempts", "errors", "remote_bytes_source", "old_bytes"]
    metrics = {
        "ticket": T,
        "method": "download_integrity",
        "eval_cmd": "python scripts/T-021_download.py list|fetch|verify (gdown 6.5.2 one file at a time, resume=True; "
                    "remote_bytes = Content-Length of a streamed drive.usercontent request; rosbags 0.11.11 Reader index only)",
        "source": {"folder_url": FOLDER_URL, "calib_id": CALIB_ID, "project_page": "https://neufieldrobotics.github.io/NUFR-M3F"},
        "runs": [dict({k: r.get(k) for k in keep}, errors=[short(e) for e in r.get("errors", [])]) for r in recs],
        "bags": bags,
        "summary": summary,
    }
    dump(metrics, TD / "metrics.json")
    raw = load(RES / "listing_raw.json")
    dump({"listing_headers": raw["folder_headers"], "calib_headers": raw["calib"]["headers"],
          "fetch": [{"name": r["name"], "remote_bytes_source": r.get("remote_bytes_source"),
                     "requery_headers": r.get("requery_headers"), "attempts": r.get("attempts"),
                     "errors": [short(e) for e in r.get("errors", [])]} for r in recs]},
         IV / "drive_responses.json")
    log(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "fetch", "verify"])
    a = ap.parse_args()
    sys.exit({"list": stage_list, "fetch": stage_fetch, "verify": stage_verify}[a.stage]())
