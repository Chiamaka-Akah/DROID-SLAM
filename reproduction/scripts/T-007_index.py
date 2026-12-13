"""T-007 figures/index.html: one section per figure with a Chinese explanation (numbers read from metrics.json)."""
import html
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("t007lib", Path(__file__).with_name("T-007_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def f4(x):
    return f"{x:.4f}"


def main():
    M = json.load(open(L.TD / "metrics.json", encoding="utf-8"))
    A = json.load(open(L.OUT / "analysis.json", encoding="utf-8"))
    s = M["summary"]
    rows_stage = []
    prev = None
    for t in L.STAGES:
        a = s[f"ate_{t}_m"]
        rows_stage.append(f"<tr><td style='text-align:left'>{t}</td><td>{a:.6f}</td>"
                          f"<td>{'' if prev is None else f'{a - prev:+.6f}'}</td><td>{s['n_poses'][t]}</td></tr>")
        prev = a
    rows_ba = []
    for ph in L.PHASES:
        d = A["ba_resid_by_phase"][ph]
        rows_ba.append(f"<tr><td style='text-align:left'>{ph}</td><td>{d['n']}</td><td>{d['n_decrease']}</td>"
                       f"<td>{s[f'ba_resid_decrease_frac_{ph}']:.6f}</td><td>{d['resid_w_before_median']:.4f}</td>"
                       f"<td>{d['resid_w_after_median']:.4f}</td></tr>")
    rows_top = []
    for x in s["top_error_frames"]:
        fl = x["flags"]
        cell = lambda v: "<b>True</b>" if v else "False"  # noqa: E731
        ke = x.get("nearest_kf_stage_err_m", {})
        rows_top.append(
            f"<tr><td>{x['fid']}</td><td>{x['err_m']:.5f}</td><td>{x['nearest_kf']}</td><td>{x['bracket_kf'][0]}..{x['bracket_kf'][1]}"
            f" ({x['gap']})</td><td>{x['kf_n_edges']}</td><td>{x['kf_conf']:.2e}</td><td>{x['n_ba_gt_worse']}/{x['n_ba_calls_with_gt']}</td>"
            f"<td>{cell(fl['motion_filter_gap'])}</td><td>{cell(fl['low_confidence'])}</td><td>{cell(fl['ba_gt_worse'])}</td>"
            f"<td>{cell(fl['few_edges'])}</td><td>{ke.get('frontend_end', float('nan')):.4f} / {ke.get('backend2_end', float('nan')):.4f}</td></tr>")
    b3 = sorted(p.name for p in L.FIG.glob("B3_disp_change_*.png"))
    gtph = s["ba_gt_by_phase"]
    sections = [
        ("B1_resid_scatter.png", "B1 weighted residual of every BA: before vs after",
         f"Each point is one <code>video.ba</code> call (all {s['n_ba_calls']} calls in ba.jsonl); x = weighted residual before BA, y = after "
         f"(<code>resid_w</code>, net px, log scale); colour = phase; dashed line = diagonal (after = before). A point below the diagonal means this BA lowered the residual. "
         f"Overall share of decreasing calls <code>ba_resid_decrease_frac</code> = {s['ba_resid_decrease_frac']:.6f} ({s['n_ba_resid_decrease']}/{s['n_ba_calls']}). "
         f"Black circles are the {s['n_ba_resid_not_decrease']} calls without a decrease (call numbers in the legend); they all sit on the diagonal, less than 2% apart."),
        ("B1_resid_timeline.png", "B1 weighted residual against the BA call index",
         "Top: grey dots = before BA, coloured dots = after BA (coloured by phase); background blocks mark the call range of each phase (init → frontend → backend1 → backend2 → filler). "
         "Bottom: after / before ratio, red line = 1. The first BA of each frontend step starts with a larger residual (a new keyframe was just added) and the next iterations lower it step by step; "
         "the first BA of each filler batch also starts higher (linear-interpolation initial guess)."),
        ("B2_pose_correction_heatmap.png", "B2 translation correction of every keyframe by each frontend BA",
         "Rows = BA calls of gid fe (the top 16 rows are init, the 1913 rows below the cyan line are frontend), columns = keyframe fid (including keyframes removed later; "
         "red ticks on top = later removed by kf_remove, green = kept). Colour = translation of <code>dpose</code> in ba.jsonl, "
         "the translation part of |T_after·T_before⁻¹| (frontend scale units, log colour scale); blank = the keyframe is not in this BA's window. "
         "The bright diagonal shows the large corrections of new keyframes entering the window; the darker vertical streaks below are older keyframes in the window, whose corrections shrink."),
        ("B2_backend_correction.png", "B2 pose correction of every keyframe by global BA (frontend_end → backend2_end)",
         f"The frontend_end camera centres are first aligned to backend2_end with an Umeyama Sim3 (no GT), then position and rotation differences are computed per keyframe. "
         f"Position differences are converted to metres with the backend2_end → GT Sim3 scale. Median translation correction {s['backend_corr_trans_m_median'] * 100:.2f} cm, "
         f"max {s['backend_corr_trans_m_max'] * 100:.2f} cm; median rotation correction {s['backend_corr_rot_deg_median']:.3f}°, "
         f"max {s['backend_corr_rot_deg_max']:.3f}°."),
    ]
    for name in b3:
        c = int(name.split("call")[1].split(".")[0])
        sections.append((name, f"B3 inverse depth before / after / relative change (call {c})",
                         "From the L1 dense export <code>dense/ba_&lt;call&gt;.npz</code>: <code>disp_before</code> / <code>disp_after</code>"
                         " (40×64 grid). One row per keyframe in the window; keyframes with a <code>feat_&lt;fid&gt;.npz</code> also show the image (only keyframes with kf index % 10 == 0 at insertion have one). "
                         "The 3rd (or 4th) column is |d_after − d_before| / d_before. The newest keyframe in the frontend window is constant before BA"
                         " (DROID initialises it with the mean inverse depth of the previous keyframe), so its relative change is the largest."))
    for t in L.STAGES:
        sections.append((f"B4_stage_traj_{t}.png", f"B4 stage trajectory, top view: {t}",
                         f"Grey line = GT camera centres (x-y plane of the GT world frame); coloured dots = camera centres of this stage after Sim3 alignment, colour = per-pose error (cm). "
                         f"ATE = {s[f'ate_{t}_m']:.4f} m ({s['n_poses'][t]} poses). "
                         + ("This stage uses all frames of traj_est.tum, ATE with evo (same as ate.json). " if t == "full" else
                            "Keyframe stages use an Umeyama Sim3, matched to GT exactly by nanosecond timestamp. ")
                         + ("kf_init is the pose of each keyframe when it was added (the motion-model initial guess, i.e. the previous keyframe's pose; the 15 init keyframes are identity); "
                            "only the 205 keyframes kept at the end are used (removed=False). " if t == "kf_init" else "")))
    sections += [
        ("B4_stage_ate.png", "B4 ATE of the five stages",
         f"Bars = ATE of each stage (m). Dashed line = paper V101 full SLAM {L.PAPER_REF['full_m']} m, dotted line = paper frontend only (odometry) {L.PAPER_REF['odometry_m']} m. "
         f"This run: frontend_end {s['ate_frontend_end_m']:.4f} m ({s['ate_frontend_end_over_paper_odometry']:.3f}× the paper's frontend value), "
         f"full {s['ate_full_m']:.4f} m ({s['ate_full_over_paper_full']:.3f}× the paper's full value)."),
        ("B5_error_timeline.png", "B5 error timeline (x axis fid)",
         "Row 1: final per-frame error (green, full) and keyframe error of each stage (each stage Sim3-aligned on its own); black triangles = the 10 frames with the largest error, grey bands mark their fid range. "
         "Row 2: motion-filter flow_mean (blue = accepted, grey = rejected, red line = threshold); green ticks at the bottom = final keyframes. "
         "Row 3: for each final keyframe, the number of active edges (blue) and the mean weight_mean of those edges (orange) at its last frontend BA (the last BA of gid fe in which it is still an endpoint of an active edge); "
         "dotted lines = 10th percentile over all (thresholds of few_edges / low_confidence); the light line is its median over the whole frontend lifetime, for reference only. "
         f"Row 4: GT effect of BA, only for the {s['ba_gt_n_calls']} calls with full before / after poses in the dump (dense/ba_*.npz): mean rotation RPE of adjacent keyframe pairs in the window, "
         "after / before ratio; segments = fid range of the BA window, red dashed line = 1.05 (above it counts as ba_gt_worse), black-edged dots = ba_gt_worse. "
         "Row 5: epipolar-error samples from T-005 (init / frontend edges only): grey dots = weighted median of each edge, short lines = weighted median of each sampled call."),
        ("B5_error_budget.png", "B5 error budget (waterfall)",
         f"kf_init → frontend_end → backend1_end → backend2_end → full. Green = the stage lowers ATE, red = it raises ATE. "
         f"backend_reduction_frac = 1 − be2/fe = {s['backend_reduction_frac']:.4f}；filler_delta_m = full − be2 = {s['filler_delta_m']:+.5f} m。"
         "Note that full uses all frames (with its own Sim3), while the first four stages use keyframes only."),
    ]
    body = []
    for name, title, text in sections:
        body.append(f"<h2>{html.escape(title)}</h2>\n<figure><img src=\"{name}\" alt=\"{name}\">"
                    f"<figcaption>{name}</figcaption></figure>\n<p>{text}</p>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>T-007 BA corrections and error budget (V1_01_easy, T-004 probe_r0)</title>
<style>
body{{font-family:"Microsoft YaHei",Segoe UI,Arial,sans-serif;max-width:1500px;margin:16px auto;padding:0 12px;color:#222;line-height:1.55}}
img{{max-width:100%;border:1px solid #ddd}} figure{{margin:10px 0}} figcaption{{font-size:12px;color:#666}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 6px;text-align:right}}
code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:2px solid #ddd;margin-top:34px}}
</style></head><body>
<h1>T-007 BA corrections and error budget</h1>
<p>Input: <code>results/T-004/probe_r0/</code> (V1_01_easy monocular, probe L1, probe_spec v1). Read-only analysis; SLAM was not re-run.
GT: default convention <code>droid_cam0</code> of <code>tools/droid_probe/gt.py</code> (probe_spec erratum v1.1). ATE always compares camera centres with x y z of the GT file (Sim3 alignment, exact nanosecond timestamp match);
full uses evo APE (translation_part, align=True, correct_scale=True), the same as ate.json.
Scripts: <code>scripts/T-007_lib.py</code>, <code>T-007_analyze.py</code> (metrics.json, error_budget.csv), <code>T-007_figures.py</code> (figures), <code>T-007_index.py</code> (this page), <code>T-007_job.sh</code>.</p>
<p>Criterion: support = the weighted BA residual decreases in ≥ 95% of BA calls, and the final trajectory can be rebuilt from the export (≤ 1e-4).
This run: <code>ba_resid_decrease_frac</code> = {s['ba_resid_decrease_frac']:.6f}, rebuild <code>recon_ok</code> = {s['recon_ok']}
(largest position difference of T_cw_final in fill.npz against traj_est.tum: {s['recon_max_abs_pos_diff']:.2e}) → verdict = <b>{s['verdict']}</b>.</p>
<h2>Error budget (error_budget.csv)</h2>
<table><tr><th>stage</th><th>ate_rmse_m</th><th>delta_from_prev_m</th><th>n_poses</th></tr>
{''.join(rows_stage)}</table>
<p>backend_reduction_frac = {s['backend_reduction_frac']:.4f}，filler_delta_m = {s['filler_delta_m']:+.6f}，
Paper reference: full {L.PAPER_REF['full_m']} m / odometry {L.PAPER_REF['odometry_m']} m.</p>
<h2>BA residual decrease (by phase)</h2>
<table><tr><th>phase</th><th>BA calls</th><th>decreases</th><th>ba_resid_decrease_frac</th><th>median resid_w before</th><th>median resid_w after</th></tr>
{''.join(rows_ba)}</table>
<p>GT effect of BA (rotation RPE of adjacent keyframe pairs, only on the {s['ba_gt_n_calls']} calls with full before / after poses): ba_gt_worse_frac = {s['ba_gt_worse_frac']:.4f}
({s['ba_gt_n_worse']} calls); by phase: {html.escape(', '.join(f"{k} {v['n_worse']}/{v['n']}" for k, v in gtph.items()))}.</p>
<h2>The 10 frames with the largest error, and module flags</h2>
<p>Nearest keyframe = the final keyframe with the closest fid (the earlier one on a tie); bracketing interval = [last keyframe ≤ fid, first keyframe &gt; fid].
motion_filter_gap threshold = 2 × median keyframe gap = {s['kf_gap_threshold_fid']:.0f}; few_edges threshold (p10 of the active edge count) = {s['kf_n_edges_p10']:.1f};
low_confidence threshold (p10 of the mean weight_mean) = {s['kf_conf_p10']:.2e}; ba_gt_worse looks at the BA calls with a GT effect that contain the nearest keyframe.</p>
<table><tr><th>fid</th><th>err_m</th><th>nearest kf</th><th>bracketing interval (gap)</th><th>active edges at last frontend BA</th><th>mean weight_mean</th><th>worse/calls</th>
<th>motion_filter_gap</th><th>low_confidence</th><th>ba_gt_worse</th><th>few_edges</th><th>nearest-kf error fe / be2 (m)</th></tr>
{''.join(rows_top)}</table>
{chr(10).join(body)}
</body></html>
"""
    (L.FIG / "index.html").write_text(page, encoding="utf-8")
    print("wrote index.html with", len(sections), "figures")


if __name__ == "__main__":
    main()
