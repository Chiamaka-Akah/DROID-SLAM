"""Summary figures of the DROID-SLAM evaluation package (adapted from DroidSLAM/scripts/server_eval_figs.py).

1. compare_<dataset>.png: ours vs paper ATE per sequence, one figure per dataset
   (TUM fr1 mono, EuRoC stereo, TartanAir mono Hard). Paper = open ring, ours = filled dot,
   so both stay visible when the values coincide.
2. failures.png: ATE / GT path length for all runs; every run above 2 % gets its own
   labelled row, so each name points at exactly one dot.

Input: <root>/tables/*.csv written by paper_compare.py. Output: <root>/tables/*.png.
Usage: python summary_figs.py <root>
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OURS = "#257de0"
PAPER = "#f47230"
FAIL = "#dc3c3d"
TXT = "#191919"
TXT2 = "#666666"
GRID = "#e6e6e6"
DPI = 200
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def short_name(ds, seq):
    if ds == "tum":
        return seq.replace("rgbd_dataset_freiburg1_", "fr1/")
    return seq


def compare(rows, ds, title, out, log=False, note=None):
    rows = [r for r in rows if r["sequence"].strip().lower() != "avg"]  # the csv ends with an avg row
    names = [short_name(ds, r["sequence"]) for r in rows]
    ours = np.array([float(r["ours_ate_m"]) for r in rows])
    paper = np.array([float(r["paper_ate_m"]) for r in rows])
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.6))
    for yi, o, p in zip(y, ours, paper):
        ax.plot([o, p], [yi, yi], color="#c8c8c8", lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(paper, y, s=110, facecolors="white", edgecolors=PAPER, linewidths=2.2, zorder=2, label="paper")
    ax.scatter(ours, y, s=45, color=OURS, zorder=3, label="ours (1 run)")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    if log:
        ax.set_xscale("log")
        ax.set_xlabel("ATE [m] (log scale)")
    else:
        ax.set_xlim(0, max(ours.max(), paper.max()) * 1.08)
        ax.set_xlabel("ATE [m]")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    style(ax)
    ax.set_title(f"{title}: mean ATE {ours.mean():.3f} m (ours) vs {paper.mean():.3f} m (paper)",
                 loc="left", color=TXT)
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3)
    if note:
        fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=10, color=TXT2)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return dict(n=len(rows), ours_mean=float(ours.mean()), paper_mean=float(paper.mean()))


DS_LABEL = {"tum": "TUM fr1 (mono)", "euroc_stereo": "EuRoC (stereo)", "tartan_mono": "TartanAir (mono)",
            "tartan_stereo": "TartanAir (stereo)", "eth3d": "ETH3D (RGB-D)", "eth3d_dark": "ETH3D dark (RGB-D)"}


def failures(rows, out, thresh_pct=2.0):
    for r in rows:
        r["pct"] = 100.0 * float(r["ate_over_path"])
    groups = ["tum", "euroc_stereo", "tartan_mono", "tartan_stereo", "eth3d", "eth3d_dark"]
    ok = {g: [r["pct"] for r in rows if r["dataset"] == g and r["pct"] <= thresh_pct] for g in groups}
    bad = sorted([r for r in rows if r["pct"] > thresh_pct], key=lambda r: -r["pct"])
    ok_groups = [g for g in groups if ok[g]]
    n_rows = len(ok_groups) + len(bad)
    fig, ax = plt.subplots(figsize=(9, 0.36 * n_rows + 2.0))
    rng = np.random.default_rng(0)
    ylabels, ypos = [], []
    yy = n_rows - 1
    for g in ok_groups:
        v = np.array(ok[g])
        ax.scatter(v, yy + rng.uniform(-0.18, 0.18, len(v)), s=26, color=OURS, edgecolors="white",
                   linewidths=0.6, zorder=3)
        n_all = sum(1 for r in rows if r["dataset"] == g)
        ylabels.append(f"{DS_LABEL[g]}  {len(v)}/{n_all} ok")
        ypos.append(yy)
        yy -= 1
    sep = yy + 0.5
    for r in bad:
        ax.scatter([r["pct"]], [yy], s=40, color=FAIL, edgecolors="white", linewidths=0.6, zorder=3)
        ylabels.append(f"{DS_LABEL[r['dataset']].split(' (')[0]} / {r['sequence']}")
        ypos.append(yy)
        yy -= 1
    ax.axhline(sep, color="#bdbdbd", lw=0.8)
    ax.axvline(thresh_pct, color=TXT2, lw=1.2, ls="--", zorder=1)
    ax.text(thresh_pct, n_rows - 0.4, "suggested 2 % threshold ", color=TXT2, fontsize=10, va="bottom", ha="right")
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels)
    for lab in ax.get_yticklabels()[len(ok_groups):]:
        lab.set_color(FAIL)
    ax.set_xscale("log")
    ax.set_xlabel("ATE / ground-truth path length [%] (log scale)")
    ax.set_ylim(-0.7, n_rows + 0.2)
    style(ax)
    where = " - all on ETH3D" if bad and all(r["dataset"].startswith("eth3d") for r in bad) else ""
    ax.set_title(f"{len(bad)} of {len(rows)} runs exceed 2 %{where}", loc="left", color=TXT)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return dict(n_runs=len(rows), n_fail=len(bad), failed=[(r["dataset"], r["sequence"], round(r["pct"], 2)) for r in bad])


def main(root):
    t = os.path.join(root, "tables")
    out = os.path.join(root, "tables")
    os.makedirs(out, exist_ok=True)
    res = {}
    res["tum"] = compare(read(os.path.join(t, "comparison_tum.csv")), "tum", "TUM-RGBD fr1, monocular",
                         os.path.join(out, "compare_tum.png"))
    res["euroc"] = compare(read(os.path.join(t, "comparison_euroc_stereo.csv")), "euroc", "EuRoC, stereo",
                           os.path.join(out, "compare_euroc_stereo.png"),
                           note="MH_04 and V2_03: evaluation with the timestamp fix (official script stamps poses 1 frame early)")
    res["tartan"] = compare(read(os.path.join(t, "comparison_tartan_mono.csv")), "tartan",
                            "TartanAir test, monocular Hard", os.path.join(out, "compare_tartan_mono_hard.png"), log=True)
    res["failures"] = failures(read(os.path.join(t, "per_sequence_all.csv")), os.path.join(out, "failures.png"))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main(sys.argv[1])
