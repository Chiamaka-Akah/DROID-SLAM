#!/usr/bin/env python
"""Per-frame error over time and error spikes for every DROID-SLAM run.

Usage: python error_spikes.py <repo_dir> <results_dir> <out_dir> [n_procs]

For each run it rebuilds the official evaluation exactly (same timestamps, same association,
same alignment as the official test_*.py), checks that the recomputed ATE equals the logged one,
then computes
  ape[i]   = per-frame position error after the official global alignment
  drift[i] = local drift over a ~1 s window: |(e[i+k]-e[i]) - (g[i+k]-g[i])| on aligned positions
Spikes = the 3 highest peaks of drift (scipy find_peaks, min separation 3 windows).
Reference frame = the frame whose drift is closest to the median drift.
Outputs per run: figures/<ds>/<seq>.png (top: ape and drift over time, bottom: spike frames)
and errors/<ds>/<seq>.csv; plus spikes.csv, recompute_check.csv, spike_hints.md.
"""
import csv
import glob
import os
import re
import sys
import traceback
from multiprocessing import Pool

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

REPO, RES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 12
DS_ROOT = os.path.join(REPO, "datasets")
LINE_C, SPIKE_C, REF_C, GAP_C = "#257de0", "#f47230", "#666666", "#ececec"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
STATS = ["brightness", "sharpness", "fast_corners", "gt_speed", "gt_ang_speed"]


def official_ate_from_log(path):
    txt = open(path, errors="replace").read()
    m = re.findall(r"'ate_score':\s*(?:np\.float64\()?([0-9.eE+-]+)", txt)
    if m:
        return float(m[-1])
    m = re.findall(r"^\s*rmse\s+([0-9.eE+-]+)", txt, re.M)
    return float(m[-1]) if m else float("nan")


def stamps(paths):
    return np.array([float(os.path.basename(p)[:-4]) for p in paths])


def evo_eval(est, tstamps, gt_file, correct_scale):
    """Same calls as test_tum.py / test_euroc.py / test_eth3d.py."""
    from evo.core.trajectory import PoseTrajectory3D
    from evo.tools import file_interface
    from evo.core import sync
    import evo.main_ape as main_ape
    from evo.core.metrics import PoseRelation
    traj_est = PoseTrajectory3D(positions_xyz=est[:, :3], orientations_quat_wxyz=est[:, 3:],
                                timestamps=np.array(tstamps))
    traj_ref = file_interface.read_tum_trajectory_file(gt_file)
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est)
    result = main_ape.ape(traj_ref, traj_est, est_name="traj", pose_relation=PoseRelation.translation_part,
                          align=True, correct_scale=correct_scale)
    est_al = result.trajectories["traj"].positions_xyz
    ref = traj_ref.positions_xyz
    ts = traj_est.timestamps
    rows = np.array([int(np.argmin(np.abs(tstamps - t))) for t in ts])
    q = traj_ref.orientations_quat_wxyz
    return dict(rmse=float(result.stats["rmse"]), ape=result.np_arrays["error_array"], rows=rows, ts=ts,
                est=est_al, gt=ref, gt_q=q)


def tartan_eval(est, gt_file, scale):
    """Same call as tartanair_tools ATEEvaluator (used by test_tartanair.py)."""
    sys.path.insert(0, os.path.join(REPO, "thirdparty", "tartanair_tools"))
    import evaluation.evaluator_base as eb
    gt = np.loadtxt(gt_file, delimiter=" ")[:, [1, 2, 0, 4, 5, 3, 6]]  # ned -> xyz, as test_tartanair.py
    gt_xyz = np.matrix(gt[:, 0:3].transpose()); est_xyz = np.matrix(est[:, 0:3].transpose())
    rot, trans, trans_error, s = eb.align(gt_xyz, est_xyz, scale)
    trans_error = np.asarray(trans_error).ravel()
    n = len(trans_error)
    # align() returns a similarity transform; find which direction reproduces its per-frame errors
    cands = {"gt->est": (np.asarray(s * rot * gt_xyz + trans).T, np.asarray(est_xyz).T),
             "est->gt": (np.asarray(gt_xyz).T, np.asarray(s * rot * est_xyz + trans).T),
             "rot*gt+t vs s*est (evaluate_ate_scale.align)": (np.asarray(rot * gt_xyz + trans).T, np.asarray(s * est_xyz).T)}
    e_al = g_al = None
    for name, (g_c, e_c) in cands.items():
        if np.allclose(np.linalg.norm(g_c - e_c, axis=1), trans_error, rtol=1e-6, atol=1e-9):
            g_al, e_al = g_c, e_c
            break
    assert e_al is not None, "no alignment direction reproduces trans_error"
    return dict(rmse=float(np.sqrt(np.mean(np.square(trans_error)))), ape=trans_error,
                rows=np.arange(n), ts=np.arange(n, dtype=float), est=e_al, gt=g_al, gt_q=gt[:n, 3:7],
                gt_m=gt[:n, :3])


def sequence_spec(ds, seq):
    """image list per trajectory row, gt file, alignment mode -- mirrors the official scripts."""
    if ds == "tum":
        d = os.path.join(DS_ROOT, "TUM-RGBD", seq)
        imgs = sorted(glob.glob(os.path.join(d, "rgb", "*.png")))[::2]
        return dict(imgs=imgs, gt=os.path.join(d, "groundtruth.txt"), kind="evo", scale=True)
    if ds == "euroc_stereo":
        d = os.path.join(DS_ROOT, "EuRoC", seq)
        cam0 = sorted(glob.glob(os.path.join(d, "mav0/cam0/data/*.png")))
        # test_euroc.py --stereo skips cam0 frames without a cam1 file when building the trajectory,
        # but labels the poses with the stamps of ALL cam0 frames. Keep both: the official stamps to
        # replicate the official number, the paired frames for the true frame of every pose.
        imgs = [p for p in cam0 if os.path.isfile(p.replace("cam0", "cam1"))]
        return dict(imgs=imgs, official_stamps=stamps(cam0), n_unpaired=len(cam0) - len(imgs),
                    gt=os.path.join(REPO, "data/euroc_groundtruth", seq + ".txt"), kind="evo", scale=True)
    if ds in ("eth3d", "eth3d_dark"):
        d = os.path.join(DS_ROOT, "ETH3D-SLAM", seq)
        imgs = sorted(glob.glob(os.path.join(d, "rgb", "*.png")))
        return dict(imgs=imgs, gt=os.path.join(d, "groundtruth.txt"), kind="evo", scale=False)
    if ds == "tartan_mono":
        d = os.path.join(DS_ROOT, "tartanair_test", "mono", seq)
        return dict(imgs=sorted(glob.glob(os.path.join(d, "*.png"))),
                    gt=os.path.join(DS_ROOT, "tartanair_test", "mono_gt", seq + ".txt"), kind="tartan", scale=True)
    if ds == "tartan_stereo":
        d = os.path.join(DS_ROOT, "tartanair_test", "stereo", seq)
        return dict(imgs=sorted(glob.glob(os.path.join(d, "image_left", "*.png"))),
                    gt=os.path.join(DS_ROOT, "tartanair_test", "stereo_gt", seq + ".txt"), kind="tartan", scale=False)
    raise ValueError(ds)


def image_stats(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return [np.nan] * 3
    if g.shape[1] != 640:
        g = cv2.resize(g, (640, int(round(g.shape[0] * 640 / g.shape[1]))), interpolation=cv2.INTER_AREA)
    fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
    return [float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var()), float(len(fast.detect(g, None)))]


def quat_angle_deg(q1, q2):
    d = np.abs(np.sum(q1 * q2, axis=1) / (np.linalg.norm(q1, axis=1) * np.linalg.norm(q2, axis=1)))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def broken(t, y, gap_after):
    """Insert NaN after every gap so that plotted lines break there."""
    if not gap_after.any():
        return t, y
    idx = np.flatnonzero(gap_after) + 1
    return np.insert(t.astype(float), idx, np.nan), np.insert(y.astype(float), idx, np.nan)


def pct(arr, v):
    a = arr[np.isfinite(arr)]
    return float(100.0 * np.mean(a <= v)) if len(a) and np.isfinite(v) else float("nan")


def run_one(job):
    ds, seq, ate_official, ate_script = job
    try:
        spec = sequence_spec(ds, seq)
        est = np.load(os.path.join(RES, ds, seq + ".traj.npy")).astype(np.float64)
        if ds == "tartan_stereo":
            est[:, :3] *= 2.5  # STEREO_SCALE_FACTOR in test_tartanair.py
        imgs = spec["imgs"]
        assert len(imgs) == len(est), f"{len(imgs)} images vs {len(est)} poses"
        replica, corrected = float("nan"), float("nan")
        if spec["kind"] == "evo":
            ev = evo_eval(est, stamps(imgs), spec["gt"], spec["scale"])
            if spec.get("n_unpaired", 0):
                corrected = ev["rmse"]
                try:  # replicate the official call with the (longer) all-cam0 stamp list
                    replica = evo_eval(est, spec["official_stamps"], spec["gt"], spec["scale"])["rmse"]
                except Exception as exc:  # noqa: BLE001
                    replica = float("nan"); print(seq, "official replica failed:", repr(exc)[:200], flush=True)
                ev["rmse_official_replica"] = replica
            ts = ev["ts"].copy()
            if ts[0] > 1e12:  # EuRoC stamps are in ns
                ts = ts / 1e9
            t = ts - ts[0]; tunit = "s"
            gt_m = ev["gt"]
        else:
            ev = tartan_eval(est, spec["gt"], spec["scale"])
            t = ev["ts"]; tunit = "frame"; gt_m = ev["gt_m"]
        n = len(ev["ape"])
        dt = float(np.median(np.diff(t))) if n > 1 else 1.0
        # Rows are the frames that have ground truth. A step > 3 x the median frame interval is
        # missing ground truth (a gap); no window, speed or line may span it.
        gap_after = np.diff(t) > 3 * dt
        gaps = [(float(t[i]), float(t[i + 1])) for i in np.flatnonzero(gap_after)]
        n_gaps_before = np.concatenate([[0], np.cumsum(gap_after)])  # gaps between row 0 and row i
        W = 1.0 if tunit == "s" else 10.0  # window: 1 s of time (TartanAir: 10 frames)
        e, g = ev["est"], ev["gt"]
        drift = np.full(n, np.nan)
        # window centred on row m: from the first row at or after t[m] - W/2 to the first row at
        # or after that + W; every row gets its own window, so uneven row spacing leaves no holes
        i_start = np.searchsorted(t, t - W / 2 - 1e-9)
        for m in range(n):
            i = int(i_start[m])
            j = int(np.searchsorted(t, t[i] + W - 1e-9))
            if t[m] - W / 2 < t[0] - 1e-9 or j >= n:
                continue  # window runs past the start or the end
            if n_gaps_before[j] != n_gaps_before[i] or t[j] - t[i] > W + 3 * dt:
                continue  # window spans missing ground truth
            drift[m] = np.linalg.norm((e[j] - e[i]) - (g[j] - g[i]))
        # GT motion (unaligned GT, metres), central difference, not across a gap
        speed = np.full(n, np.nan); ang = np.full(n, np.nan)
        if n > 2:
            dtt = (t[2:] - t[:-2])
            ok_c = ~(gap_after[:-1] | gap_after[1:])
            speed[1:-1] = np.where(ok_c, np.linalg.norm(gt_m[2:] - gt_m[:-2], axis=1) / dtt, np.nan)
            ang[1:-1] = np.where(ok_c, quat_angle_deg(ev["gt_q"][2:], ev["gt_q"][:-2]) / dtt, np.nan)
        # spikes: local maxima of drift with valid drift on both neighbours (no peaks at gap
        # edges), at least 3 windows apart in time, highest 3
        fin = np.isfinite(drift)
        dfin = np.nan_to_num(drift, nan=0.0)
        interior = np.zeros(n, bool)
        interior[1:-1] = fin[1:-1] & fin[:-2] & fin[2:]
        cand_pk, _ = find_peaks(dfin)
        cand_pk = cand_pk[interior[cand_pk]]
        peaks = []
        for p in cand_pk[np.argsort(-dfin[cand_pk], kind="stable")]:
            if all(abs(t[p] - t[q]) >= 3 * W for q in peaks):
                peaks.append(int(p))
        top = np.array(sorted(peaks[:3]), dtype=int) if peaks else np.array([int(np.argmax(dfin))])
        # reference frame: drift closest to the median, within 5-95 % of the sequence
        lo, hi = int(0.05 * n), int(0.95 * n)
        cand = np.arange(lo, hi) if hi > lo else np.arange(n)
        cand = cand[fin[cand]] if fin[cand].any() else cand
        mid = np.nanmedian(drift[cand])
        ref = int(cand[np.nanargmin(np.abs(drift[cand] - mid))])
        k = "1s" if tunit == "s" else "10rows"
        # image stats on a subsample (for percentiles) plus the spike and reference frames
        stride = max(1, n // 200)
        sample = sorted(set(range(0, n, stride)) | set(top.tolist()) | {ref})
        st = {i: image_stats(imgs[ev["rows"][i]]) for i in sample}
        S = {name: np.array([st[i][j] for i in sample]) for j, name in enumerate(STATS[:3])}
        S["gt_speed"], S["gt_ang_speed"] = speed, ang
        # per-frame csv
        ed = os.path.join(OUT, "errors", ds); os.makedirs(ed, exist_ok=True)
        with open(os.path.join(ed, seq + ".csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["traj_row", "image", f"t_{tunit}", "ape_m", f"drift_{k}_m", "gt_speed", "gt_ang_speed_deg"])
            for i in range(n):
                w.writerow([int(ev["rows"][i]), os.path.basename(imgs[ev["rows"][i]]), f"{t[i]:.4f}",
                            f"{ev['ape'][i]:.6f}", f"{drift[i]:.6f}", f"{speed[i]:.5f}", f"{ang[i]:.4f}"])
        # figure
        fig = plt.figure(figsize=(13, 8.2))
        gs = fig.add_gridspec(3, 4, height_ratios=[2.0, 1.5, 3.0], hspace=0.45, wspace=0.18)
        ax1 = fig.add_subplot(gs[0, :]); ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
        ax1.plot(*broken(t, ev["ape"], gap_after), color=LINE_C, lw=1.3)
        ax2.plot(*broken(t, drift, gap_after), color=LINE_C, lw=1.3)
        ax1.set_ylabel("APE [m]")
        ax2.set_ylabel("local drift [m]\n(" + ("1 s window)" if tunit == "s" else "10-frame window)"))
        ax2.set_xlabel(f"time [{tunit}]")
        for ax in (ax1, ax2):
            for g0, g1 in gaps:
                ax.axvspan(g0, g1, color=GAP_C, lw=0, zorder=0)
            ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        for r_, i in enumerate(top):
            for ax in (ax1, ax2):
                ax.axvline(t[i], color=SPIKE_C, lw=1.2, ls="-", zorder=0)
            ax1.annotate(f"#{r_ + 1}", (t[i], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -10),
                         textcoords="offset points", color=TXT, fontsize=9, fontweight="bold")
        for ax in (ax1, ax2):
            ax.axvline(t[ref], color=REF_C, lw=1.0, ls="--", zorder=0)
        ax1.annotate("ref", (t[ref], 1.0), xycoords=("data", "axes fraction"), xytext=(3, -24),
                     textcoords="offset points", color=TXT2, fontsize=9)
        def close(a, b):
            return bool(abs(a - b) <= 1e-6 + 1e-4 * abs(b))
        cmp_val = ev["rmse"]
        good = close(cmp_val, ate_official)
        if np.isfinite(corrected):  # reported = stamp-fixed evaluation; also replicate the script's own value
            good = good and close(replica, ate_script)
            head = (f"{ds} / {seq}   ATE {ate_official:.4f} m, timestamp bug fixed (recomputed {corrected:.4f}, "
                    f"{'match' if good else 'MISMATCH'}); unfixed official script printed {ate_script:.4f} "
                    f"(poses stamped 1 frame early)")
        else:
            head = (f"{ds} / {seq}   ATE {ate_official:.4f} m (recomputed {ev['rmse']:.4f}, "
                    f"{'match' if good else 'MISMATCH'})   orange = top-3 drift spikes, dashed = reference frame")
        if gaps:
            head += "   gray = no ground truth"
        fig.suptitle(head, x=0.01, ha="left", fontsize=10, color=TXT)
        panels = [(f"#{j + 1}", i) for j, i in enumerate(top)] + [("ref", ref)]
        spikes_out = []
        for c, (name, i) in enumerate(panels[:4]):
            ax = fig.add_subplot(gs[2, c])
            im = cv2.imread(imgs[ev["rows"][i]], cv2.IMREAD_COLOR)
            stretched = False
            if im is not None:
                if im.mean() < 40:  # display-only contrast stretch for dark frames
                    lo_, hi_ = np.percentile(im, [1, 99.5])
                    im = np.clip((im.astype(np.float32) - lo_) * 255.0 / max(hi_ - lo_, 1.0), 0, 255).astype(np.uint8)
                    stretched = True
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(SPIKE_C if name != "ref" else REF_C); s.set_linewidth(2)
            vals = dict(zip(STATS[:3], st[i])); vals["gt_speed"] = speed[i]; vals["gt_ang_speed"] = ang[i]
            P = {s_: pct(S[s_], vals[s_]) for s_ in STATS}
            u = "s" if tunit == "s" else "frame"
            ax.set_title(f"{name}  t={t[i]:.1f} {tunit}  row {int(ev['rows'][i])}"
                         + ("\n(display contrast-stretched)" if stretched else ""), fontsize=8, color=TXT)
            ax.set_xlabel(f"APE {ev['ape'][i]*100:.1f} cm, drift {drift[i]*100:.1f} cm\n"
                          f"bright {vals['brightness']:.0f} (p{P['brightness']:.0f}), "
                          f"sharp {vals['sharpness']:.0f} (p{P['sharpness']:.0f})\n"
                          f"FAST {vals['fast_corners']:.0f} (p{P['fast_corners']:.0f})\n"
                          + (f"v {vals['gt_speed']:.2f} m/{u} (p{P['gt_speed']:.0f}), " if np.isfinite(vals['gt_speed']) else "v n/a, ")
                          + (f"w {vals['gt_ang_speed']:.0f} deg/{u} (p{P['gt_ang_speed']:.0f})" if np.isfinite(vals['gt_ang_speed']) else "w n/a"),
                          fontsize=7.5, color=TXT)
            spikes_out.append(dict(dataset=ds, sequence=seq, label=name, traj_row=int(ev["rows"][i]),
                                   image=os.path.basename(imgs[ev["rows"][i]]), t=round(float(t[i]), 3), t_unit=tunit,
                                   ape_m=round(float(ev["ape"][i]), 5), drift_m=round(float(drift[i]), 5),
                                   **{s_: round(float(vals[s_]), 3) for s_ in STATS},
                                   **{s_ + "_pct": round(P[s_], 1) for s_ in STATS}))
        fd = os.path.join(OUT, "figures", ds); os.makedirs(fd, exist_ok=True)
        fig.savefig(os.path.join(fd, seq + ".png"), dpi=100, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return dict(ok=True, ds=ds, seq=seq, official=ate_official, recomputed=cmp_val, match=good, script=ate_script, replica=replica if np.isfinite(replica) else "",
                    corrected=corrected if np.isfinite(corrected) else "",
                    n_unpaired=spec.get("n_unpaired", 0), n_eval=n, n_traj=len(est), window_rows=k, n_gt_gaps=len(gaps),
                    spikes=spikes_out)
    except Exception:
        return dict(ok=False, ds=ds, seq=seq, official=ate_official, err=traceback.format_exc()[-800:])


def main():
    jobs = []
    for r in csv.DictReader(open(os.path.join(RES, "summary.csv"))):
        ds, seq = r["dataset"], r["sequence"]
        if os.path.exists(os.path.join(RES, ds, seq + ".traj.npy")):
            script = official_ate_from_log(os.path.join(RES, ds, seq + ".log"))
            fixed = os.path.join(RES, ds, seq + ".fixed_eval.log")
            reported = official_ate_from_log(fixed) if os.path.exists(fixed) else script
            jobs.append((ds, seq, reported, script))
    only = os.environ.get("ONLY")
    if only:
        jobs = [j for j in jobs if j[1] in only.split(",")]
    print(f"{len(jobs)} runs", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with Pool(NPROC) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs)):
            res.append(r)
            print(f"[{i + 1}/{len(jobs)}] {r['ds']}/{r['seq']} ok={r['ok']} "
                  f"{'match=' + str(r.get('match')) if r['ok'] else r['err'].splitlines()[-1]}", flush=True)
    res.sort(key=lambda r: (r["ds"], r["seq"]))
    with open(os.path.join(OUT, "recompute_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "sequence", "reported_ate_m", "recomputed_ate_m", "match",
                    "unfixed_official_script_ate_m", "unfixed_script_replicated_m", "cam0_frames_without_cam1",
                    "eval_rows", "traj_rows", "drift_window", "gt_gaps", "error"])
        for r in res:
            w.writerow([r["ds"], r["seq"], r["official"], r.get("recomputed", ""), r.get("match", ""),
                        r.get("script", "") if r.get("replica", "") != "" else "", r.get("replica", ""),
                        r.get("n_unpaired", ""),
                        r.get("n_eval", ""), r.get("n_traj", ""), r.get("window_rows", ""), r.get("n_gt_gaps", ""),
                        "" if r["ok"] else r["err"].splitlines()[-1]])
    sp = [s for r in res if r["ok"] for s in r["spikes"]]
    if sp:
        with open(os.path.join(OUT, "spikes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sp[0].keys()))
            w.writeheader(); w.writerows(sp)
    # co-occurring image / motion features at spikes (association only, not causation)
    flags = {"dark (brightness <= p10)": lambda s: s["brightness_pct"] <= 10,
             "blurred (sharpness <= p10)": lambda s: s["sharpness_pct"] <= 10,
             "low texture (FAST <= p10)": lambda s: s["fast_corners_pct"] <= 10,
             "fast translation (speed >= p90)": lambda s: s["gt_speed_pct"] >= 90,
             "fast rotation (ang. speed >= p90)": lambda s: s["gt_ang_speed_pct"] >= 90}
    md = ["# 误差尖峰处的图像和运动特征（只是伴随关系，不是因果）", "",
          "每条序列取局部漂移最高的 3 个尖峰。特征的百分位是相对同一序列自身的分布；若尖峰与特征无关，"
          "每一项预期约 10% 的尖峰会被标记。", "",
          "| 数据集 | 尖峰数 | " + " | ".join(flags) + " |", "|---|---|" + "---|" * len(flags)]
    for ds in sorted({s["dataset"] for s in sp}):
        ss = [s for s in sp if s["dataset"] == ds and s["label"] != "ref"]
        md.append(f"| {ds} | {len(ss)} | " + " | ".join(
            f"{sum(1 for s in ss if fn(s))} ({100 * np.mean([fn(s) for s in ss]):.0f}%)" for fn in flags.values()) + " |")
    open(os.path.join(OUT, "spike_hints.md"), "w").write("\n".join(md) + "\n")
    nbad = sum(1 for r in res if not r["ok"] or not r.get("match"))
    print(f"done: {len(res)} runs, {nbad} failed or mismatched", flush=True)


if __name__ == "__main__":
    main()
