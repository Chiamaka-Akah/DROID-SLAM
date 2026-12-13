"""T-015: copy of scripts/T-012_run_demo_traj.py with the read-only recorder tools/droid_probe (level L1,
research/probe_spec.md v1) installed before the first Droid(args) and closed after save_reconstruction.
Only three changes vs T-012: (1) droid_probe.install before the main loop, (2) probe.close(status=...) after
save_reconstruction, its return value -> run.json probe_meta, (3) output directory results/T-015/<seq>_r0/.

T-012 docstring: re-run the official demo.py flow (external/DROID-SLAM/demo.py) once on one TUM sequence and also save the
full trajectory returned by droid.terminate(), plus read-only timing and CUDA memory statistics.

Two modes:
  launcher (default): `python scripts/T-012_run_demo_traj.py <seq>` starts a fresh child process with
                      cwd = external/DROID-SLAM, records wall_s and writes run.json (merging the child's info).
  child (--child):    imports the official demo module and runs demo.py lines 111-137 with demo.image_stream /
                      Droid / demo.save_reconstruction. Nothing inside Droid is wrapped or replaced.

The argparse parser is rebuilt from the add_argument calls in demo.py (read with ast), so every algorithm parameter
keeps its demo.py default; only the 5 IO flags of T-011 are set.
"""
import ast
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Robotics\DroidSLAM")
DROID = ROOT / "external" / "DROID-SLAM"
PY = r"D:\Softeware\miniconda\envs\droid\python.exe"
T = "T-015"
MB = 1024.0 ** 2


def demo_parser():
    """Replay every parser.add_argument(...) call of demo.py on a fresh ArgumentParser."""
    tree = ast.parse((DROID / "demo.py").read_text(encoding="utf-8"))
    types = {"str": str, "int": int, "float": float}
    parser = argparse.ArgumentParser()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            pos = [ast.literal_eval(a) for a in node.args]
            kw = {}
            for k in node.keywords:
                if k.arg == "type":
                    kw["type"] = types[k.value.id]
                else:
                    kw[k.arg] = ast.literal_eval(k.value)
            parser.add_argument(*pos, **kw)
    return parser


def child(seq, out):
    import numpy as np
    import torch

    sys.path.insert(0, str(DROID))
    import demo                      # official demo.py (appends 'droid_slam' to sys.path; cwd = external/DROID-SLAM)
    from demo import Droid, DroidAsync

    info = {"phases_raw": {}}
    timing = {"load_s": 0.0, "track_s": 0.0, "terminate_s": 0.0, "save_s": 0.0}
    phases = {}
    cur = {"name": None, "t0": None}

    def begin(name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        cur["name"], cur["t0"] = name, time.perf_counter()

    def end():
        torch.cuda.synchronize()
        dt = time.perf_counter() - cur["t0"]
        name = cur["name"]
        timing[f"{name}_s"] += dt
        p = phases.setdefault(name, {"peak_reserved_mb": 0.0, "peak_alloc_mb": 0.0})
        p["peak_reserved_mb"] = max(p["peak_reserved_mb"], torch.cuda.max_memory_reserved() / MB)
        p["peak_alloc_mb"] = max(p["peak_alloc_mb"], torch.cuda.max_memory_allocated() / MB)
        cur["name"] = None

    def dump(extra=None):
        mem = {"phases": phases,
               "peak_reserved_mb": max([p["peak_reserved_mb"] for p in phases.values()] or [0.0]),
               "peak_alloc_mb": max([p["peak_alloc_mb"] for p in phases.values()] or [0.0]),
               "vram_total_mb": torch.cuda.get_device_properties(0).total_memory / MB,
               "gpu_name": torch.cuda.get_device_name(0)}
        rec = dict(info, timing=timing, memory=mem)
        if extra:
            rec.update(extra)
        with open(out / "child.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, default=str)

    imagedir = ROOT / "data" / "tum" / seq / "rgb"
    parser = demo_parser()
    args = parser.parse_args([f"--imagedir={imagedir}",
                              f"--calib={DROID / 'calib' / 'tum3.txt'}",
                              f"--weights={ROOT / 'data' / 'weights' / 'droid.pth'}",
                              "--disable_vis",
                              f"--reconstruction_path={out / 'reconstruction.pth'}"])
    info["args_parsed"] = dict(vars(args))

    # ---- demo.py lines 111-137 ----
    args.stereo = False
    torch.multiprocessing.set_start_method('spawn')

    droid = None

    # need high resolution depths
    if args.reconstruction_path is not None:
        args.upsample = True

    # T-015 change 1: install the read-only recorder before the first Droid(args)
    sys.path.insert(0, str(ROOT / "tools"))
    import droid_probe
    probe = droid_probe.install(out / "probe", level="L1", args=args)

    n_fed = 0
    fed_names = sorted(os.listdir(args.imagedir))[::args.stride]
    begin("track")
    for (t, image, intrinsics) in demo.image_stream(args.imagedir, args.calib, args.stride):
        if t < args.t0:
            continue

        if not args.disable_vis:
            demo.show_image(image[0])

        if droid is None:
            args.image_size = [image.shape[2], image.shape[3]]
            end()
            begin("load")
            droid = DroidAsync(args) if args.asynchronous else Droid(args)
            end()
            begin("track")

        droid.track(t, image, intrinsics=intrinsics)
        n_fed += 1
    end()
    info["args"] = dict(vars(args))
    info["n_frames_total"] = len(os.listdir(args.imagedir))
    info["n_frames_fed"] = n_fed
    dump()

    begin("terminate")
    traj_est = droid.terminate(demo.image_stream(args.imagedir, args.calib, args.stride))
    end()
    dump()

    if args.reconstruction_path is not None:
        begin("save")
        demo.save_reconstruction(droid, args.reconstruction_path)
        end()
    # ---- end of the demo.py flow ----

    # T-015 change 2: close the recorder; its return value goes to run.json probe_meta
    info["probe_meta"] = probe.close(status="ok")
    dump()

    video = droid.video2 if hasattr(droid, "video2") else droid.video
    info["n_keyframes"] = int(video.counter.value)

    # save the trajectory: timestamp = fed image file name, pose = terminate() output (camera-to-world, [t, q xyzw])
    traj_est = np.asarray(traj_est)
    np.save(out / "traj_est.npy", traj_est)
    names = fed_names          # terminate() fills every frame of image_stream (t0 = 0 by default)
    with open(out / "traj_est.tum", "w", encoding="utf-8") as f:
        for name, row in zip(names, traj_est):
            ts = f"{float(Path(name).stem):.6f}"
            f.write(ts + " " + " ".join(f"{float(v):.9f}" for v in row[:7]) + "\n")
    info["traj_rows"] = int(len(traj_est))
    dump()
    print(f"[T-015 child] fed={n_fed} traj_rows={len(traj_est)} keyframes={info['n_keyframes']} "
          f"timing={timing}", flush=True)


def launcher(seq):
    out = ROOT / "results" / T / f"{seq}_r0"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(ROOT / "scripts" / "T-015_run_demo_probe.py"), "--child", seq]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    t0 = time.time()
    with open(out / "stdout.log", "w", encoding="utf-8") as fo, open(out / "stderr.log", "w", encoding="utf-8") as fe:
        p = subprocess.run(cmd, cwd=str(DROID), env=env, stdout=fo, stderr=fe)
    wall = time.time() - t0
    err = (out / "stderr.log").read_text(encoding="utf-8", errors="replace")
    cj = out / "child.json"
    ch = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else {}
    if p.returncode == 0 and (out / "reconstruction.pth").exists() and (out / "traj_est.tum").exists():
        status = "ok"
    elif "out of memory" in err.lower():
        status = "oom"
    else:
        status = "failed"
    rec = {"seq": seq, "cmd": cmd, "cwd": str(DROID), "status": status, "exit_code": p.returncode,
           "wall_s": round(wall, 2),
           "args": ch.get("args", ch.get("args_parsed", {})),
           "timing": ch.get("timing", {}), "memory": ch.get("memory", {}),
           "n_frames_total": ch.get("n_frames_total"), "n_frames_fed": ch.get("n_frames_fed"),
           "n_keyframes": ch.get("n_keyframes"), "traj_rows": ch.get("traj_rows"),
           "probe": "L1", "probe_meta": ch.get("probe_meta")}
    if status != "ok":
        rec["error"] = err.strip().splitlines()[-20:]
    with open(out / "run.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(f"{seq}: status={status} exit={p.returncode} wall_s={wall:.1f}", flush=True)
    sys.exit(0 if status == "ok" else 1)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        seq = sys.argv[2]
        child(seq, ROOT / "results" / T / f"{seq}_r0")
    else:
        launcher(sys.argv[1])
