"""Per-sequence failure table for the DROID-SLAM official evals.

Adds the ground-truth path length to each row of results/summary.csv and the ratio
ATE / path length, plus attempt history from runs.txt. Writes results/fail_table.csv.
Run from the DROID-SLAM repo root.
"""
import csv
import os
import sys

import numpy as np

O = sys.argv[1]
D = "datasets"


def gt_xyz(ds, seq):
    if ds == "tum":
        p, cols = f"{D}/TUM-RGBD/{seq}/groundtruth.txt", (1, 2, 3)
    elif ds == "euroc_stereo":
        p, cols = f"data/euroc_groundtruth/{seq}.txt", (1, 2, 3)
    elif ds.startswith("eth3d"):
        p, cols = f"{D}/ETH3D-SLAM/{seq}/groundtruth.txt", (1, 2, 3)
    elif ds == "tartan_mono":
        p, cols = f"{D}/tartanair_test/mono_gt/{seq}.txt", (0, 1, 2)
    elif ds == "tartan_stereo":
        p, cols = f"{D}/tartanair_test/stereo_gt/{seq}.txt", (0, 1, 2)
    else:
        return None
    if not os.path.exists(p):
        return None
    a = np.loadtxt(p, comments="#", usecols=cols)
    return a


history = {}
for line in open(os.path.join(O, "runs.txt")):
    parts = line.split()
    if len(parts) >= 4:
        history.setdefault((parts[1], parts[2]), []).append(parts[3].split("=", 1)[1])

rows = []
for r in csv.DictReader(open(os.path.join(O, "summary.csv"))):
    xyz = gt_xyz(r["dataset"], r["sequence"])
    length = float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()) if xyz is not None else float("nan")
    ate = float(r["ate_m"]) if r["ate_m"] not in ("", "None") else float("nan")
    rows.append(dict(dataset=r["dataset"], sequence=r["sequence"], final_status=r["status"],
                     attempts_rc=";".join(history.get((r["dataset"], r["sequence"]), [])),
                     ate_m=ate, gt_path_m=length, ate_over_path=ate / length if length > 0 else float("nan")))

with open(os.path.join(O, "fail_table.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

for ds in sorted({r["dataset"] for r in rows}):
    rs = sorted([r for r in rows if r["dataset"] == ds], key=lambda r: -r["ate_over_path"])
    ratios = np.array([r["ate_over_path"] for r in rs])
    print(f"## {ds}: n={len(rs)} path median {np.median([r['gt_path_m'] for r in rs]):.1f} m, "
          f"ATE/path median {np.median(ratios):.4f}")
    for r in rs[:6]:
        print(f"   {r['sequence']:34s} ATE {r['ate_m']:.4f} m  path {r['gt_path_m']:7.1f} m  "
              f"ratio {r['ate_over_path']:.4f}  rc {r['attempts_rc']}")
