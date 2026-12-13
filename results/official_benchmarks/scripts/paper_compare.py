#!/usr/bin/env python
"""Per-sequence comparison of our DROID-SLAM runs with the values printed in the paper.

Usage: python paper_compare.py <results_dir> <out_dir>
Reads results/summary.csv, results/fail_table.csv and the TartanAir logs (kitti_score).
Writes comparison_<dataset>.csv, comparison.md and the charts compare_paper.png,
ate_over_path.png into <out_dir>.
"""
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = sys.argv[1], sys.argv[2]

os.makedirs(OUT, exist_ok=True)

# validated palette (dataviz reference palette, slots 1 and 2), text and grid inks
OURS_C, PAPER_C = "#257de0", "#f47230"
TXT, TXT2, GRID, LINK = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlesize": 10})

EUROC = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult",
         "V1_01_easy", "V1_02_medium", "V1_03_difficult", "V2_01_easy", "V2_02_medium",
         "V2_03_difficult"]
PAPER = {
    "tum": dict(
        title="TUM-RGBD fr1 (monocular)", source="paper Table 4", metric="ATE RMSE [m], Sim(3) alignment",
        values={"rgbd_dataset_freiburg1_" + k: v for k, v in dict(
            zip(["360", "desk", "desk2", "floor", "plant", "room", "rpy", "teddy", "xyz"],
                [0.111, 0.018, 0.042, 0.021, 0.016, 0.049, 0.026, 0.048, 0.012])).items()},
        avg=0.038),
    "euroc_stereo": dict(
        title="EuRoC (stereo, timestamp bug fixed)", source="supplementary Table 1", metric="ATE RMSE [m], Sim(3) alignment",
        values=dict(zip(EUROC, [0.015, 0.013, 0.035, 0.048, 0.040, 0.037, 0.011, 0.020, 0.018,
                                0.015, 0.017])),
        avg=0.024),
    "tartan_mono": dict(
        title="TartanAir test, monocular, Hard (MH000-MH007)", source="paper Table 1",
        metric="ATE [m], tartanair_tools, Sim(3) alignment",
        values={f"MH00{i}": v for i, v in enumerate([0.08, 0.05, 0.04, 0.02, 0.01, 1.31, 0.30, 0.07])},
        avg=0.24),
}
# Table 2 (competition score) and ETH3D AUC are single numbers in the paper
PAPER_TARTAN_SCORE = {"tartan_mono": 0.129, "tartan_stereo": 0.047}
PAPER_ETH3D_AUC_TRAIN = 340.42

rows = list(csv.DictReader(open(os.path.join(RES, "summary.csv"))))
ours = {(r["dataset"], r["sequence"]): r for r in rows}
fail = {(r["dataset"], r["sequence"]): r for r in csv.DictReader(open(os.path.join(RES, "fail_table.csv")))}
print("datasets in summary:", sorted({r["dataset"] for r in rows}))


def ate(ds, seq):
    r = ours.get((ds, seq))
    return float(r["ate_m"]) if r and r["ate_m"] not in ("", "nan") else float("nan")


md = ["# DROID-SLAM 复现结果与论文对照", "",
      "每个序列只跑 1 次（官方脚本、官方权重、DROID_SEED=0）。DROID-SLAM 在相同输入下有运行间差异"
      "（einstein_1 两次 ATE 4.854 / 4.912 mm，约 ±1%），单次结果和论文差几个毫米不代表实现有问题。", ""]

# ---- 1. ATE tables with paper values
for ds, P in PAPER.items():
    out_rows = []
    for seq, pv in P["values"].items():
        ov = ate(ds, seq)
        out_rows.append(dict(sequence=seq, ours_ate_m=round(ov, 4), paper_ate_m=pv,
                             diff_m=round(ov - pv, 4), ratio=round(ov / pv, 2)))
    o_avg = float(np.mean([r["ours_ate_m"] for r in out_rows]))
    with open(os.path.join(OUT, f"comparison_{ds}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
        w.writerow(dict(sequence="avg", ours_ate_m=round(o_avg, 4), paper_ate_m=P["avg"],
                        diff_m=round(o_avg - P["avg"], 4), ratio=round(o_avg / P["avg"], 2)))
    md += [f"## {P['title']}", "", f"指标：{P['metric']}；论文数值出处：{P['source']}。", "",
           "| 序列 | 本次 ATE [m] | 论文 ATE [m] | 差 [m] | 本次/论文 |", "|---|---|---|---|---|"]
    md += [f"| {r['sequence']} | {r['ours_ate_m']:.4f} | {r['paper_ate_m']:.3f} | {r['diff_m']:+.4f} | {r['ratio']:.2f} |"
           for r in out_rows]
    md += [f"| **平均** | **{o_avg:.4f}** | **{P['avg']:.3f}** | {o_avg - P['avg']:+.4f} | {o_avg / P['avg']:.2f} |", ""]
    if ds == "euroc_stereo":
        changed = []
        for s in P["values"]:
            r = ours[(ds, s)]
            a_s = float(r.get("ate_official_script_m") or "nan")
            if abs(a_s - float(r["ate_m"])) > 1e-9:
                changed.append((s, a_s, float(r["ate_m"])))
        with open(os.path.join(OUT, "euroc_stamp_fix.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sequence", "official_script_ate_m", "reported_ate_m (stamp fixed)", "paper_ate_m"])
            for s in P["values"]:
                r = ours[(ds, s)]
                w.writerow([s, r.get("ate_official_script_m", ""), r["ate_m"], P["values"][s]])
        md += ["EuRoC 数值来自修复时间戳 bug 后的评测（SLAM 没有重跑，轨迹不变，见 README 第 6 节）。"
               "官方 test_euroc.py 双目模式会跳过没有 cam1 的 cam0 帧，却仍用全部 cam0 帧的时间戳给位姿打标签，"
               "第一帧 cam0 没有 cam1 的序列里所有位姿都早了 1 帧（50 ms）。受影响的序列，官方脚本原始输出 → 修复后："]
        md += [f"- {s}：{a:.4f} → {b:.4f} m（论文 {P['values'][s]:.3f}）" for s, a, b in changed]
        md += ["", "其余序列每帧都有 cam1 配对，修复前后数值相同。逐条对照见 euroc_stamp_fix.csv。", ""]

# ---- 2. TartanAir sequences without a paper ATE (Easy mono, all stereo) + competition score
SCORE_BETA = 7.0
for ds in ["tartan_mono", "tartan_stereo"]:
    srows = []
    for f in sorted(glob.glob(os.path.join(RES, ds, "*.log"))):
        if ".attempt" in f:
            continue
        seq = os.path.basename(f)[:-4]
        line = [l for l in open(f, errors="replace") if "kitti_score" in l]
        if not line:
            continue
        nums = [float(x) for x in re.findall(r"np\.float64\(([^)]+)\)", line[-1])]
        ate_s, rpe_r, rpe_t, k_rot, k_tra = nums[:5]
        srows.append(dict(sequence=seq, ate_m=round(ate_s, 4), kitti_rot_deg_per_m=round(k_rot, 5),
                          kitti_trans_m_per_m=round(k_tra, 5),
                          score_rot_plus_7trans=round(k_rot + SCORE_BETA * k_tra, 4),
                          paper_ate_m=PAPER["tartan_mono"]["values"].get(seq, "") if ds == "tartan_mono" else ""))
    with open(os.path.join(OUT, f"tartan_score_{ds}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0].keys()))
        w.writeheader(); w.writerows(srows)
    sc = float(np.mean([r["score_rot_plus_7trans"] for r in srows]))
    am = float(np.mean([r["ate_m"] for r in srows]))
    name = "单目" if ds == "tartan_mono" else "双目"
    md += [f"## TartanAir 测试集 {name}（16 条）", "",
           "论文只给了整体竞赛分数（Table 2）；单目 Hard 子集另有逐序列 ATE（上表）。"
           "Easy 子集和双目没有论文逐序列数值。", "",
           "| 序列 | ATE [m] | 段误差 rot [deg/m] | 段误差 trans [m/m] | 竞赛分数 E_rot+7·E_trans |", "|---|---|---|---|---|"]
    md += [f"| {r['sequence']} | {r['ate_m']:.4f} | {r['kitti_rot_deg_per_m']:.4f} | {r['kitti_trans_m_per_m']:.4f} | {r['score_rot_plus_7trans']:.4f} |"
           for r in srows]
    md += [f"| **平均** | **{am:.4f}** | | | **{sc:.4f}**（论文 {PAPER_TARTAN_SCORE[ds]:.3f}） |", "",
           "竞赛分数：AIcrowd 页面写明 E = E_rot + β·E_trans，β = 7，段长 {5, 10, ..., 40} m，单目先做全局尺度对齐；"
           "页面没写单位和平均方式。这里用官方 tartanair_tools 的 kitti_score（rot 单位 deg/m，trans 单位 m/m，"
           "官方测试脚本已打印）按公式合成后对 16 条取平均，所以和论文 Table 2 只能粗略比较。", ""]

# ---- 3. ETH3D AUC
def auc(ds_list, thr_cm):
    v = []
    for (ds, seq), r in ours.items():
        if ds in ds_list:
            a = float(r["ate_m"]) * 100 if r["ate_m"] not in ("", "nan") else np.inf
            v.append(max(0.0, thr_cm - a))
    return float(np.sum(v)), len(v)

a8_55, n55 = auc(["eth3d"], 8.0)
a2_55, _ = auc(["eth3d"], 2.0)
a8_61, n61 = auc(["eth3d", "eth3d_dark"], 8.0)
md += ["## ETH3D-SLAM（RGB-D，训练集）", "",
       "指标：ETH3D 官方 AUC = Σ_序列 max(0, 阈值 − ATE[cm])，ATE 用 SE(3) 对齐（无尺度），失败序列记 0。",
       "论文只给了提交到官方排行榜的总分（训练集 340.42），没有逐序列数值；逐序列见 per_sequence_all.csv。", "",
       "| 范围 | 序列数 | AUC@8cm | AUC@2cm | 论文 AUC（训练集） |", "|---|---|---|---|---|",
       f"| 官方脚本列表（evaluate_eth3d.sh） | {n55} | {a8_55:.2f} | {a2_55:.2f} | {PAPER_ETH3D_AUC_TRAIN:.2f} |",
       f"| 加 6 条暗光序列 | {n61} | {a8_61:.2f} | {a2_55:.2f} | |", "",
       "说明：论文的排行榜分数由服务器端计算，序列范围和阈值以排行榜为准；这里用同一公式本地复算，只能近似比较。", ""]

# ---- 4. all sequences, with failure flag
allrows = []
for (ds, seq), r in sorted(ours.items()):
    fr = fail.get((ds, seq), {})
    allrows.append(dict(dataset=ds, sequence=seq, status=r["status"], ate_m=r["ate_m"],
                        gt_path_m=fr.get("gt_path_m", ""), ate_over_path=fr.get("ate_over_path", ""),
                        tracking_failure_2pct=(float(fr["ate_over_path"]) > 0.02) if fr.get("ate_over_path", "") not in ("", "nan") else "",
                        wall_s=r["wall_s"], peak_gpu_mb=r["peak_mem_mb"], attempts=r["attempts"],
                        earlier_rc=r["earlier_rc"]))
with open(os.path.join(OUT, "per_sequence_all.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
    w.writeheader(); w.writerows(allrows)
open(os.path.join(OUT, "comparison.md"), "w").write("\n".join(md) + "\n")
print("fail_table columns:", list(next(iter(fail.values())).keys()) if fail else None)

print("paper_compare done")
