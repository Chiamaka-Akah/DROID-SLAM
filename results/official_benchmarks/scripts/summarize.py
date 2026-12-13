"""Collect per-sequence results of the official DROID-SLAM evaluations.

Reads <results>/runs.txt plus each <dataset>/<seq>.log and writes summary.csv and
summary.md. Failed / timed-out runs stay in the table; means are over successful
runs only and the counts are shown next to them.
"""
import csv
import os
import re
import sys

import numpy as np

O = sys.argv[1]
ETH3D_OFFICIAL = "eth3d"

runs, history = {}, {}
runs_file = os.path.join(O, "runs.txt")
if os.path.exists(runs_file):
    for line in open(runs_file):
        parts = line.split()
        if len(parts) < 4:
            continue
        ds, seq = parts[1], parts[2]
        kv = dict(x.split("=", 1) for x in parts[3:] if "=" in x)
        runs[(ds, seq)] = kv  # the latest attempt is the reported one
        history.setdefault((ds, seq), []).append(kv.get("rc", ""))

rows = []
for (ds, seq), kv in sorted(runs.items()):
    log = os.path.join(O, ds, f"{seq}.log")
    txt = open(log, errors="ignore").read() if os.path.exists(log) else ""
    if ds.startswith("tartan"):
        hits = re.findall(r"'ate_score':\s*(?:np\.float64\()?([0-9.eE+-]+)", txt)
    else:
        hits = re.findall(r"^\s*rmse\s+([0-9.eE+-]+)", txt, re.M)
    ate = float(hits[-1]) if hits else None
    ate_script, src = ate, "official script log"
    fixed = os.path.join(O, ds, f"{seq}.fixed_eval.log")
    if ds == "euroc_stereo" and os.path.exists(fixed):
        fh = re.findall(r"^\s*rmse\s+([0-9.eE+-]+)", open(fixed, errors="ignore").read(), re.M)
        if fh:  # stamp-fixed evaluation of the same trajectory (eval_euroc_fixed.py)
            ate, src = float(fh[-1]), "stamp-fixed evaluation"
    rc = kv.get("rc", "")
    if rc == "nodata":
        status = "nodata"
    elif rc == "124":
        status = "timeout"
    elif rc == "137":
        status = "killed"
    elif rc == "0" and ate is not None:
        status = "ok"
    else:
        status = "failed"
    if "out of memory" in txt or "OutOfMemoryError" in txt:
        status += "(OOM)"
    earlier = history[(ds, seq)][:-1]
    rows.append(dict(dataset=ds, sequence=seq, status=status, rc=rc,
                     ate_m=ate, ate_source=src, ate_official_script_m=ate_script,
                     wall_s=kv.get("wall", "").rstrip("s"),
                     peak_mem_mb=kv.get("peakMB", ""),
                     attempts=len(history[(ds, seq)]),
                     earlier_rc=",".join(earlier)))

with open(os.path.join(O, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["dataset"])
    w.writeheader()
    w.writerows(rows)

lines = ["# DROID-SLAM official evaluations (liyun, GPU1, synchronous, seed 0)", "",
         "ATE in metres: evo APE translation RMSE (TUM, EuRoC, ETH3D) or the TartanAir",
         "evaluator's ate_score. Means use successful runs only; failures stay listed.", "",
         "| dataset | runs | ok | mean ATE (ok runs) | extra |", "|---|---|---|---|---|"]
for ds in sorted({r["dataset"] for r in rows}):
    rs = [r for r in rows if r["dataset"] == ds]
    ok = [r["ate_m"] for r in rs if r["status"] == "ok"]
    extra = ""
    if ds == ETH3D_OFFICIAL:
        cm = 100 * np.array([r["ate_m"] if r["status"] == "ok" else np.inf for r in rs])
        extra = (f"AUC@2cm {np.sum(np.clip(2.0 - cm, 0, None)):.2f}, "
                 f"AUC@8cm {np.sum(np.clip(8.0 - cm, 0, None)):.2f} (failed = 0)")
    mean = f"{np.mean(ok):.4f}" if ok else "-"
    lines.append(f"| {ds} | {len(rs)} | {len(ok)} | {mean} | {extra} |")
lines += ["", "EuRoC stereo ATE comes from the stamp-fixed evaluation (eval_euroc_fixed.py,",
          "patches/test_euroc_stereo_stamp_fix.patch) of the same trajectories; the official script",
          "stamps poses one frame early when a cam0 frame has no cam1 file. The script's own value",
          "is kept in summary.csv as ate_official_script_m."]
lines += ["", "Reported value = latest attempt. Only crashed runs (rc != 0: error, 137 = SIGKILL /",
          "host out of memory, 124 = timeout) are retried, once, with the same command; the earlier",
          "rc is listed. Runs that finished (rc 0) are never rerun, even when tracking failed.", "",
          "| dataset | sequence | status | ATE (m) | wall (s) | peak GPU MB | attempts | earlier rc |",
          "|---|---|---|---|---|---|---|---|"]
for r in rows:
    ate = f"{r['ate_m']:.4f}" if r["ate_m"] is not None else "-"
    lines.append(f"| {r['dataset']} | {r['sequence']} | {r['status']} | {ate} | "
                 f"{r['wall_s']} | {r['peak_mem_mb']} | {r['attempts']} | {r['earlier_rc'] or '-'} |")
open(os.path.join(O, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:8 + len({r['dataset'] for r in rows})]))
