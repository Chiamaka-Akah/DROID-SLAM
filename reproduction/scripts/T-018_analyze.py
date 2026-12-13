"""T-018 (T-017 figure plus each peak's GT angular speed as a multiple of the sequence mean; T-017 = T-016 with the first 5 s excluded from peak picking): error-source figure for TUM fr3/long_office_household from T-012 results only (no SLAM re-run, CPU only).
Per-frame Sim(3) error, 1 s local drift, greedy peaks, measured image/motion cues with a fixed label rule."""
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Robotics\DroidSLAM")
T = "T-018"
SEQ = "rgbd_dataset_freiburg3_long_office_household"
SEQDIR = ROOT / "data" / "tum" / SEQ
RD = ROOT / "results" / "T-012" / f"{SEQ}_r0"
TD = ROOT / "research" / "tickets" / T
FIG = TD / "figures"
MIN_SEP_S = 5.0
INIT_S = 5.0  # first 5 s (initialization) excluded from peak picking
N_PEAKS = 3
CUES = ["laplacian_var", "texture_frac", "ang_speed_dps", "lin_speed_mmps", "brightness"]


def align():
    from evo.core import sync
    from evo.core.metrics import PoseRelation
    from evo.tools import file_interface
    import evo.main_ape as main_ape
    ref = file_interface.read_tum_trajectory_file(str(SEQDIR / "groundtruth.txt"))
    est = file_interface.read_tum_trajectory_file(str(RD / "traj_est.tum"))
    ref, est = sync.associate_trajectories(ref, est)
    res = main_ape.ape(ref, est, pose_relation=PoseRelation.translation_part, align=True, correct_scale=True)
    est_al = copy.deepcopy(est)
    est_al.align(ref, correct_scale=True)
    return ref, est_al, float(res.stats["rmse"])


def est_image_names():
    """Map each est timestamp (as written in traj_est.tum) to its rgb/ file name."""
    names = {}
    for line in open(RD / "traj_est.tum", encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            s = line.split()[0]
            names[round(float(s), 6)] = s + ".png"
    return names


def quat_to_R(q):  # q = x y z w
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gt_speeds(ts):
    g = np.loadtxt(SEQDIR / "groundtruth.txt", comments="#")
    gt_t, gt_p, gt_q = g[:, 0], g[:, 1:4], g[:, 4:8]
    ang, lin = [], []
    for t in ts:
        a = int(np.argmin(np.abs(gt_t - (t - 0.1))))
        b = int(np.argmin(np.abs(gt_t - (t + 0.1))))
        dt = gt_t[b] - gt_t[a]
        if dt <= 0:
            ang.append(np.nan)
            lin.append(np.nan)
            continue
        Rr = quat_to_R(gt_q[a]).T @ quat_to_R(gt_q[b])
        th = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
        ang.append(th / dt)
        lin.append(1000.0 * np.linalg.norm(gt_p[b] - gt_p[a]) / dt)
    return np.array(ang), np.array(lin)


def image_cues(path):
    g = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)
    tex = float((np.hypot(gx, gy) > 50).mean())
    return lap, tex, float(g.mean())


def pct(arr, x):
    a = arr[np.isfinite(arr)]
    return float(100.0 * np.mean(a <= x))


def label_rule(pc, cu):
    if pc["laplacian_var"] <= 10:
        return "motion blur", f"motion blur (sharpness p{pc['laplacian_var']:.0f})"
    if pc["texture_frac"] <= 10:
        return "low texture", f"low texture (textured {100 * cu['texture_frac']:.0f}%, p{pc['texture_frac']:.0f})"
    if pc["ang_speed_dps"] >= 90:
        return "fast rotation", f"fast rotation ({cu['ang_speed_dps']:.0f} deg/s, p{pc['ang_speed_dps']:.0f})"
    if pc["lin_speed_mmps"] >= 90:
        return "fast translation", f"fast translation ({cu['lin_speed_mmps']:.0f} mm/s, p{pc['lin_speed_mmps']:.0f})"
    if pc["brightness"] <= 5 or pc["brightness"] >= 95:
        return "over/under exposure", f"over/under exposure (brightness p{pc['brightness']:.0f})"
    return "no single cue", (f"no single cue (sharp p{pc['laplacian_var']:.0f}, "
                             f"rot p{pc['ang_speed_dps']:.0f})")


def main():
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    ref, est, ate_m = align()
    ts = np.asarray(ref.timestamps, dtype=float)
    ets = np.asarray(est.timestamps, dtype=float)
    pg, pe = ref.positions_xyz, est.positions_xyz
    n = len(ts)
    err_mm = 1000.0 * np.linalg.norm(pe - pg, axis=1)
    t_s = ets - ets[0]
    # 1 s local drift
    drift = np.full(n, np.nan)
    for i in range(n):
        if t_s[i] + 1.0 > t_s[-1]:
            continue
        j = int(np.argmin(np.abs(t_s - (t_s[i] + 1.0))))
        drift[i] = 1000.0 * np.linalg.norm((pe[j] - pe[i]) - (pg[j] - pg[i]))
    # greedy peaks
    order = np.argsort(-np.nan_to_num(drift, nan=-1))
    chosen = []
    for i in order:
        if np.isnan(drift[i]) or t_s[i] < INIT_S:
            continue
        if all(abs(t_s[i] - t_s[j]) >= MIN_SEP_S for j in chosen):
            chosen.append(int(i))
        if len(chosen) == N_PEAKS:
            break
    chosen = sorted(chosen, key=lambda i: t_s[i])
    # cues over all frames
    names = est_image_names()
    imgs = [names[round(float(x), 6)] for x in ets]
    lap, tex, bri = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, nm in enumerate(imgs):
        lap[i], tex[i], bri[i] = image_cues(SEQDIR / "rgb" / nm)
    ang, lin = gt_speeds(ets)
    ang_mean = float(np.nanmean(ang))
    allc = {"laplacian_var": lap, "texture_frac": tex, "ang_speed_dps": ang, "lin_speed_mmps": lin, "brightness": bri}
    from scipy.stats import spearmanr
    spear = {}
    for k, v in allc.items():
        m = np.isfinite(drift) & np.isfinite(v)
        spear[k] = float(spearmanr(drift[m], v[m]).correlation)
    peaks = []
    for k, i in enumerate(chosen):
        cu = {c: float(allc[c][i]) for c in CUES}
        pc = {c: pct(allc[c], cu[c]) for c in CUES}
        lab, lab_txt = label_rule(pc, cu)
        peaks.append({"name": "ABC"[k], "index": int(i), "t_s": float(t_s[i]), "timestamp": float(ets[i]),
                      "image": imgs[i], "drift_mm": float(drift[i]), "err_mm": float(err_mm[i]),
                      "cues": cu, "percentiles": pc, "label": lab, "label_text": lab_txt,
                      "ang_ratio_to_mean": cu["ang_speed_dps"] / ang_mean})
    np.savez(FIG / "E1_error_sources_data.npz", t_s=t_s, err_mm=err_mm, drift_mm=drift, ang_dps=ang)
    labels, fonts = plot(t_s, err_mm, drift, peaks, ate_m)
    side = {"figure": "E1_error_sources.png", "size_in": [12.1, 5.0], "dpi": 300, "fonts_pt": fonts,
            "labels": labels, "peaks": peaks, "n_frames": n, "ate_rmse_m": ate_m, "min_sep_s": MIN_SEP_S, "init_band_s": [0.0, INIT_S],
            "ang_speed_mean_dps": ang_mean,
            "spearman_drift": spear}
    json.dump(side, open(FIG / "E1_error_sources.json", "w", encoding="utf-8"), indent=2)
    write_index(peaks, spear, ate_m)
    disp = json.load(open(TD / "dispatch.json", encoding="utf-8-sig"))["dispatched_at"]
    dt0 = datetime.fromisoformat(disp[:26] + disp[-6:])
    elapsed = round((datetime.now(timezone.utc) - dt0).total_seconds() / 60.0, 1)
    summ = {"n_peaks": len(peaks), "fig_width_in": 12.1, "fig_height_in": 5.0, "fig_dpi": 300, "init_excluded_s": INIT_S, "ang_speed_mean_dps": ang_mean, "ate_rmse_m": ate_m, "ate_rmse_mm": 1000.0 * ate_m,
            "rms_err_mm": float(np.sqrt(np.mean(err_mm ** 2))), "n_frames": n,
            "t_end_s": float(t_s[-1]), "drift_defined_frac": float(np.isfinite(drift).mean()),
            "drift_median_mm": float(np.nanmedian(drift)), "err_median_mm": float(np.median(err_mm))}
    for p in peaks:
        nm = p["name"]
        summ[f"peak_{nm}_t_s"] = p["t_s"]
        summ[f"peak_{nm}_drift_mm"] = p["drift_mm"]
        summ[f"peak_{nm}_err_mm"] = p["err_mm"]
        summ[f"peak_{nm}_label"] = p["label"]
        summ[f"peak_{nm}_ang_ratio"] = p["ang_ratio_to_mean"]
        for c in CUES:
            summ[f"peak_{nm}_{c}"] = p["cues"][c]
            summ[f"peak_{nm}_{c}_pct"] = p["percentiles"][c]
    for c in CUES:
        summ[f"spearman_drift_{c}"] = spear[c]
    summ["max_abs_spearman"] = float(max(abs(v) for v in spear.values()))
    summ["analysis_s"] = round(time.time() - t0, 1)
    summ["elapsed_min"] = elapsed
    m = {"ticket": T, "method": "droid_slam_mono",
         "eval_cmd": "python scripts/T-018_analyze.py (T-012 traj_est.tum; evo associate + APE translation_part, "
                     "align=True, correct_scale=True; no SLAM re-run, CPU only)",
         "runs": [{"condition": "error_sources", "run": 0, "status": "ok", "ate_rmse_m": ate_m,
                   "dir": "results/T-012/rgbd_dataset_freiburg3_long_office_household_r0"}],
         "summary": summ}
    json.dump(m, open(TD / "metrics.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(summ, indent=1))


def plot(t, err, drift, peaks, ate_m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Arial"
    TICK, LAB, LEG, LET, CAP = 11, 12, 12, 14, 11
    W, H = 12.1, 5.0
    fig = plt.figure(figsize=(W, H), dpi=300)
    labels = []
    # top panel: ~2.2 in tall, full width; title left and legend right on the row above it
    TOP_H = 2.05
    top_y = H - 0.40 - TOP_H
    ax = fig.add_axes([0.62 / W, top_y / H, (W - 0.62 - 0.12) / W, TOP_H / H])
    l_err, l_dr = "per-frame Sim(3) error", "1 s local drift"
    ax.plot(t, drift, color="0.25", lw=0.9, label=l_dr, zorder=2)
    ax.plot(t, err, color="tab:green", lw=2.0, label=l_err, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(t[0], t[-1])
    lo = np.nanmin(np.concatenate([err[err > 0], drift[drift > 0]]))
    hi = np.nanmax(np.concatenate([err, drift]))
    ax.set_ylim(lo * 0.8, hi * 3.2)
    ax.axvspan(0.0, INIT_S, color="0.85", alpha=0.8, zorder=0.5, lw=0)
    l_init = "initialization"
    ax.text(INIT_S / 2, np.sqrt(lo * 0.8 * hi * 3.2), l_init, rotation=90, ha="center", va="center", fontsize=CAP,
            color="0.2", zorder=4,
            bbox=dict(boxstyle="square,pad=0.15", fc="0.85", ec="none", alpha=0.85))
    labels.append(l_init)
    for p in peaks:
        ax.axvspan(p["t_s"] - 0.5, p["t_s"] + 0.5, color="#a8dca8", alpha=0.6, zorder=1, lw=0)
        ax.text(p["t_s"], hi * 1.25, p["name"], ha="center", va="bottom", fontsize=LET, fontweight="bold")
        labels.append(p["name"])
    ax.set_xlabel("time [s]", fontsize=LAB, labelpad=1)
    ax.set_ylabel("[mm]", fontsize=LAB, labelpad=2)
    ax.tick_params(labelsize=TICK, pad=2)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=LEG, frameon=False, ncol=2,
              borderaxespad=0.1, handlelength=1.6, columnspacing=1.2)
    ax.grid(alpha=0.25, which="major")
    labels += ["time [s]", "[mm]", l_err, l_dr] + [tl.get_text() for tl in ax.get_xticklabels() + ax.get_yticklabels()]
    title = f"TUM fr3/long_office_household - DROID-SLAM monocular - ATE {1000 * ate_m:.1f} mm"
    fig.text(0.62 / W, (H - 0.10) / H, title, ha="left", va="top", fontsize=LAB, fontweight="bold")
    labels.append(title)
    # bottom: frames at peaks, one equal-width column each; captions centred over the image
    k = len(peaks)
    col_w = (W - 0.10) / k
    img_h = 1.62
    img_w = img_h * 4 / 3
    y_img = 0.06
    caps = []
    for i, p in enumerate(peaks):
        xc = 0.05 + (i + 0.5) * col_w
        a = fig.add_axes([(xc - img_w / 2) / W, y_img / H, img_w / W, img_h / H])
        im = cv2.cvtColor(cv2.imread(str(SEQDIR / "rgb" / p["image"])), cv2.COLOR_BGR2RGB)
        a.imshow(im)
        a.set_xticks([])
        a.set_yticks([])
        l1 = f"{p['name']}  t = {p['t_s']:.1f} s | drift {p['drift_mm']:.0f} mm | err {p['err_mm']:.0f} mm"
        l2 = line2(p, p["label_text"])
        yb = y_img + img_h
        caps.append(fig.text(xc / W, (yb + 0.26) / H, l1, ha="center", va="bottom", fontsize=CAP))
        caps.append(fig.text(xc / W, (yb + 0.04) / H, l2, ha="center", va="bottom", fontsize=CAP, fontweight="bold"))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    # line 2 must fit its column; if any does not, drop the label basis (percentiles) for all peaks, keep "x mean"
    l2s = caps[1::2]
    if any(t2.get_window_extent(r).width > (col_w - 0.15) * 300 for t2 in l2s):
        for t2, p in zip(l2s, peaks):
            t2.set_text(line2(p, p["label"]))
        fig.canvas.draw()
        print("INFO line 2 shortened (label basis dropped)")
    for i in range(len(peaks)):
        labels += [caps[2 * i].get_text(), caps[2 * i + 1].get_text()]
    bbs = [c.get_window_extent(r) for c in caps] + [ax.get_tightbbox(r)]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            if bbs[i].overlaps(bbs[j]):
                print("WARN text overlap", i, j)
    for b in bbs:
        if b.x0 < 0 or b.x1 > W * 300:
            print("WARN text outside figure", b)
    fig.savefig(FIG / "E1_error_sources.png", dpi=300)
    plt.close(fig)
    return [s for s in labels if s], {"tick": TICK, "label": LAB, "legend": LEG, "peak_letter": LET, "caption": CAP}


def line2(p, lab_txt):
    return f"{lab_txt}  |  rotation {p['cues']['ang_speed_dps']:.0f} deg/s = {p['ang_ratio_to_mean']:.1f}x mean"


def write_index(peaks, spear, ate_m):
    rows = "".join(f"<tr><td>{p['name']}</td><td>{p['t_s']:.2f}</td><td>{p['drift_mm']:.1f}</td>"
                   f"<td>{p['err_mm']:.1f}</td><td>{p['label']}</td><td>{p['cues']['ang_speed_dps']:.1f}</td>"
                   f"<td>{p['ang_ratio_to_mean']:.2f}</td></tr>" for p in peaks)
    sp = "".join(f"<tr><td>{k}</td><td>{v:+.3f}</td></tr>" for k, v in spear.items())
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>T-018 error sources</title></head><body>
<h1>T-018 - error sources with rotation speed vs mean, initialization excluded (TUM fr3/long_office_household, T-012 trajectory)</h1>
<p>ATE (Sim(3)) = {1000 * ate_m:.2f} mm. Data: <a href="E1_error_sources_data.npz">E1_error_sources_data.npz</a>,
sidecar: <a href="E1_error_sources.json">E1_error_sources.json</a>.</p>
<img src="E1_error_sources.png" style="max-width:100%">
<h2>Peaks (greedy: largest 1 s drift first among t &gt;= 5 s, &gt;= 5 s apart, 3 peaks; 0-5 s initialization band excluded)</h2>
<table border="1"><tr><th>peak</th><th>t [s]</th><th>drift [mm]</th><th>err [mm]</th><th>label</th><th>rotation [deg/s]</th><th>x mean</th></tr>{rows}</table>
<h2>Label rule (first match wins; percentiles over all frames)</h2>
<ol><li>laplacian_var pct &lt;= 10: motion blur</li><li>texture_frac pct &lt;= 10: low texture</li>
<li>ang_speed_dps pct &gt;= 90: fast rotation</li><li>lin_speed_mmps pct &gt;= 90: fast translation</li>
<li>brightness pct &lt;= 5 or &gt;= 95: over/under exposure</li><li>otherwise: no single cue</li></ol>
<h2>Spearman correlation of 1 s drift with each cue (all frames)</h2>
<table border="1"><tr><th>cue</th><th>rho</th></tr>{sp}</table>
</body></html>"""
    (FIG / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
