"""T-025 step 3 (copy of scripts/T-024_commit_mem.py, only the paths changed): log the system commit memory (record only; nothing is decided from it). CPU only, no GPU context.

  before:          one reading before the run -> results/T-025/commit_before.json
                   commit free = (CommitLimit - CommitTotal) x PageSize (GetPerformanceInfo), C: free space,
                   GPU memory used per nvidia-smi.
  sample STOPFILE: reads GetPerformanceInfo every 0.5 s (rows -> results/T-025/commit_samples.csv) until STOPFILE
                   exists, then writes research/tickets/T-025/intervention/commit_memory.json:
                   {before_commit_free_mb, commit_limit_mb, min_commit_free_mb, n_samples, c_free_gb,
                    gpu_used_mb_before}
MB = 2**20 bytes, GB = 2**30 bytes.
"""
import ctypes
import ctypes.wintypes as wt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Robotics\DroidSLAM")
RES = ROOT / "results" / "T-025"
OUT = ROOT / "research" / "tickets" / "T-025" / "intervention" / "commit_memory.json"
MB = 2.0 ** 20


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", wt.DWORD), ("ProcessCount", wt.DWORD), ("ThreadCount", wt.DWORD)]


def perf():
    pi = PERFORMANCE_INFORMATION()
    pi.cb = ctypes.sizeof(pi)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        raise OSError("GetPerformanceInfo failed")
    ps = pi.PageSize
    return {"commit_free_mb": (pi.CommitLimit - pi.CommitTotal) * ps / MB,
            "commit_limit_mb": pi.CommitLimit * ps / MB, "commit_total_mb": pi.CommitTotal * ps / MB}


def before():
    p = perf()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    rec = {"t": time.time(), "before_commit_free_mb": round(p["commit_free_mb"], 1),
           "commit_limit_mb": round(p["commit_limit_mb"], 1), "commit_total_mb": round(p["commit_total_mb"], 1),
           "c_free_gb": round(shutil.disk_usage("C:\\").free / 2.0 ** 30, 3), "gpu_used_mb_before": float(smi)}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "commit_before.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("before:", rec, flush=True)


def sample(stopfile):
    stop = Path(stopfile)
    vals = []
    with open(RES / "commit_samples.csv", "w", encoding="utf-8") as f:
        f.write("t,commit_free_mb,commit_total_mb,commit_limit_mb\n")
        while True:
            p = perf()
            vals.append(p["commit_free_mb"])
            f.write(f"{time.time():.3f},{p['commit_free_mb']:.1f},{p['commit_total_mb']:.1f},"
                    f"{p['commit_limit_mb']:.1f}\n")
            f.flush()
            if stop.exists():
                break
            time.sleep(0.5)
    b = json.loads((RES / "commit_before.json").read_text(encoding="utf-8"))
    rec = {"before_commit_free_mb": b["before_commit_free_mb"], "commit_limit_mb": b["commit_limit_mb"],
           "min_commit_free_mb": round(min(vals), 1), "n_samples": len(vals), "c_free_gb": b["c_free_gb"],
           "gpu_used_mb_before": b["gpu_used_mb_before"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print("commit_memory:", rec, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "before":
        before()
    else:
        sample(sys.argv[2])
