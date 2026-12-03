"""T-006: research/tickets/T-006/figures/index.html (one section per figure; numbers taken from metrics.json)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TD = ROOT / "research" / "tickets" / "T-006"
FIG = TD / "figures"


def main():
    m = json.loads((TD / "metrics.json").read_text(encoding="utf-8"))
    s = m["summary"]
    dt = s["detail"]
    tags = dt["tags"]
    lf = dt["fe_edge_lifetime"]
    er = dt["fe_edges_by_end_reason"]
    fr = dt["frames"]
    dg = dt["diagnostics"]
    rows_html = "".join(
        f"<tr><td>{t}</td><td>{v['call']}</td><td>{v['gid']}</td><td>{v['phase']}</td><td>{v['step']}</td><td>{v['iter']}</td>"
        f"<td>{v['n_kf']}</td><td>{v['n_active']}</td><td>{v['n_new']}</td><td>{v['n_inactive_used']}</td>"
        f"<td>[{v['t0']}, {v['t1']})</td><td>{v['window_fid'][0]}..{v['window_fid'][1]}</td><td>{v['span_max']}</td>"
        f"<td>{v['n_long_range']}</td></tr>" for t, v in tags.items())
    g1 = "".join(f'<figure><img src="G1_graph_{t}.png" alt="G1 {t}"><figcaption>G1_graph_{t}.png</figcaption></figure>'
                 for t in tags)
    adj = [p.name for p in sorted(FIG.glob("G2_adjacency_*.png"))]
    g2 = "".join(f'<figure><img src="{a}" alt="{a}"><figcaption>{a}</figcaption></figure>' for a in adj)
    inv_ok = all(s[k] == 0 for k in ["n_replay_mismatch", "n_endpoint_violation", "n_duplicate_edges", "n_kf_order_violation"])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>T-006 frame graph structure (V1_01_easy, T-004 probe_r0)</title>
<style>
body{{font-family:"Microsoft YaHei",Segoe UI,Arial,sans-serif;max-width:1500px;margin:16px auto;padding:0 12px;color:#222;line-height:1.55}}
img{{max-width:100%;border:1px solid #ddd}} figure{{margin:10px 0}} figcaption{{font-size:12px;color:#666}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 6px;text-align:right}}
code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:2px solid #ddd;margin-top:34px}} .ok{{color:#2a7a2a;font-weight:bold}}
</style></head><body>
<h1>T-006 frame graph structure</h1>
<p>Input: <code>results/T-004/probe_r0/probe/</code> (V1_01_easy monocular, probe L1, probe_spec v1). Read-only analysis; SLAM was not re-run.
Scripts: <code>scripts/T-006_lib.py</code> (reading, replay, invariants), <code>T-006_analyze.py</code> (metrics.json),
<code>T-006_figures.py</code> (static figures and animation), <code>T-006_viewer.py</code> (interactive viewer), <code>T-006_index.py</code> (this page).</p>

<h2>Invariants (all {s['n_rows_checked']} rows of graph.jsonl)</h2>
<table><tr><th>Invariant</th><th>Violating rows</th></tr>
<tr><td style="text-align:left">1 Replay: replaying edge_add / edge_rm per gid gives exactly the active set of the row</td><td>{s['n_replay_mismatch']}</td></tr>
<tr><td style="text-align:left">2 Endpoints: both fids of every active edge are in the row's kf list</td><td>{s['n_endpoint_violation']}</td></tr>
<tr><td style="text-align:left">3 No duplicate edges</td><td>{s['n_duplicate_edges']}</td></tr>
<tr><td style="text-align:left">4 kf list strictly increasing in fid (checked only on the {dg['n_rows_order_checked']} fe / be1 / be2 rows; the fill graphs fill&lt;b&gt; are unsorted by design, and {dg['n_fill_rows_kf_unsorted']} of them are indeed not increasing)</td><td>{s['n_kf_order_violation']}</td></tr>
</table>
<p class="ok">{'All four counts are 0, so the criterion gives support.' if inv_ok else 'Some invariant count is above 0, so the criterion gives refute.'}</p>
<p>Extra consistency checks (not among the 4 invariants, supporting evidence only): during replay, "add an edge that already exists" {dg['add_already_live']} times and "remove an edge that does not exist" {dg['rm_not_live']} times;
rebuilding inactive_used of every fe row from the replayed inactive store with the source rule <code>ii_inac &gt;= t0-3 and jj_inac &gt;= t0-3</code> gives {dg['n_fe_rows_inactive_selection_mismatch']} mismatching rows;
rows with an inactive_used endpoint outside the kf list: {dg['n_rows_inactive_endpoint_violation']}; keyframes kept at the end of the frontend match <code>state/frontend_end.npz</code>: {'yes' if dg['kept_keyframes_match_frontend_end'] else 'no'}.</p>

<h2>Key moments</h2>
<p>The frontend has {dt['n_fe_steps']} steps (_update calls 0..{dt['n_fe_steps'] - 1}); fe25/fe50/fe75 take the last BA of step = floor(q × {dt['n_fe_steps']}) = {dt['tag_steps']['fe25']} / {dt['tag_steps']['fe50']} / {dt['tag_steps']['fe75']};
init = last BA of the initialization; frontend_end = last BA of the frontend; be1 / be2 = the first BA of each of the two backend passes.</p>
<table><tr><th>tag</th><th>call</th><th>gid</th><th>phase</th><th>step</th><th>iter</th><th>n kf</th><th>active</th><th>new in this step</th>
<th>inactive used</th><th>window [t0,t1)</th><th>window fid</th><th>max kf span</th><th>edges with span&gt;20</th></tr>{rows_html}</table>

<h2>G1 arc diagrams (7 key moments)</h2>
<p><b>How to read:</b> the x axis is the keyframe fid (input image index, i.e. time); each edge (i, j) is a half-circle arc, drawn above for i&lt;j and below for i&gt;j, so a pair of edges in both directions is mirror-symmetric.
Colour = edge age (number of BAs since it was added, viridis scale 0..{s['fe_max_age']}); <span style="color:#e31a1c">red</span> = edges added in this unit (frontend: the same step; init, backend and fill: the whole graph is built at once, so all edges are red);
grey = inactive edges used by this BA; line width ∝ weight_mean; blue shading = the optimisation window [t0, t1) of this BA (nodes inside the window are also blue; keyframe poses before t0 are fixed).
Frontend moments have two panels: the top shows the whole sequence (dashed box = range of the bottom panel), the bottom zooms into the active region, with ticks at each keyframe fid.</p>
<ul>
<li><b>init</b>: {tags['init']['n_kf']} keyframes used for initialization (the camera barely moves after fid 0; the next keyframe is 108), {tags['init']['n_active']} neighborhood edges (index difference ≤ 3), all with age {tags['init']['max_age']} at the last BA.</li>
<li><b>fe25 / fe50 / fe75 / frontend_end</b>: the frontend graph always covers only the latest short stretch: {tags['fe25']['n_active']} / {tags['fe50']['n_active']} / {tags['fe75']['n_active']} / {tags['frontend_end']['n_active']} active edges,
of which {tags['fe25']['n_new']} / {tags['fe50']['n_new']} / {tags['fe75']['n_new']} / {tags['frontend_end']['n_new']} are red (added in this step); the grey arcs outside the window (on the left) are inactive edges that left the active set but still take part in BA.</li>
<li><b>be1 / be2</b>: the backend rebuilds the graph over all {dt['be1_n_kf']} keyframes (proximity), {s['be1_n_edges']} / {s['be2_n_edges']} edges, of which {s['be1_n_long_range_edges']} / {dt['be2_n_long_range_edges']} are long-range edges with a kf index span &gt; 20; the largest span is {dt['be1_span_max']} (almost end to end: V1_01_easy passes the same area of one room again and again).</li>
</ul>
{g1}
<h3>G1_graph_anim.gif (animation of the whole frontend)</h3>
<p>One frame every 4 frontend steps, using the last BA of that step (129 frames; the last one is step {dt['tag_steps']['frontend_end']}). The top panel shows the whole sequence, the bottom follows the active region. The frontend graph moves along the time axis like a sliding window: new edges (red) always appear at the right end, old edges turn yellow and are removed or become inactive (grey).</p>
<figure><img src="G1_graph_anim.gif" alt="G1 animation"><figcaption>G1_graph_anim.gif</figcaption></figure>

<h2>G2 adjacency matrices</h2>
<p>Row = source keyframe i, column = target keyframe j (cells = keyframe indices in the buffer, ticks show fid); colour = weight_mean of that active edge, grey cells = inactive edges used by this BA.
Frontend moments: the left panel shows all keyframes in the buffer (the edges are squeezed into the bottom-right corner), the right panel zooms into the block with edges, showing the band near the diagonal and the grey inactive edges to the left of the window.
Backend moments: the right panel is a histogram of edge spans (log y axis), the red dashed line is the long-range threshold 20; the bands far from the diagonal are the long-range edges created when the camera revisits an area.</p>
{g2}

<h2>G2_edge_lifetime.png (lifetime of every edge in the frontend graph)</h2>
<p>The frontend graph (gid fe) added {dt['fe_edges_added']} edges in total ({dt['fe_edges_by_source'].get('neighborhood', 0)} neighborhood, {dt['fe_edges_by_source'].get('proximity', 0)} proximity). Each edge is one bar, from the moment it was added to the moment it was removed;
the x axis is the frontend step, the fractional part = position of the event among the BAs of that step (init counts as step -1). Colour = reason for removal:
age {er['age']}, max_factors {er['max_factors']}, kf_removed {er['kf_removed']}, bad {er['bad']}, init_warmup {er['init_warmup']}; still alive at the end of the frontend: {er['alive_at_end']}.
Top left: all edges (each lives only a few steps, so together they form a thin diagonal band); bottom left: zoom on the edges added in steps 250..257, labelled fid_i&gt;fid_j.
Right: lifetime histograms in steps (top) and in BAs taken part in (bottom). Edges removed for age all lived {lf['age']['n_ba']['min']:.0f}..{lf['age']['n_ba']['max']:.0f} BAs (max_age = 20; removal happens when age &gt; 20 at the start of a step);
edges that disappeared because their keyframe was removed all lived only 1..3 steps (the removed keyframe is the third from last, so its edges exist for at most 3 steps).</p>
<figure><img src="G2_edge_lifetime.png" alt="edge lifetime"><figcaption>G2_edge_lifetime.png</figcaption></figure>

<h2>G3_keyframe_timeline.png (what happens to every input frame)</h2>
<p>Tracking uses stride 2, {fr['n_frames_in']} frames in total: the motion filter rejects {fr['n_rejected']} and accepts {fr['n_accepted']} as keyframes; {fr['n_kf_removed']} of them are later removed by the frontend and {fr['n_kf_kept']} are kept until the end of the frontend (= n_kf_final).
Top: three swim lanes. Middle: flow_mean of the motion filter (log y axis), dashed line = filter_thresh {fr['flow_thresh']}, frames above it are accepted; at the start of the sequence (fid 0..about 100, the first about 50 input frames) the camera barely moves and flow_mean is only about 0.13.
Bottom: video.distance of removed keyframes at the removal check (red crosses), dashed line = 2 × keyframe_thresh = {fr['kf_remove_thresh']}, below it the keyframe is removed; short green ticks are the kept keyframes.</p>
<figure><img src="G3_keyframe_timeline.png" alt="keyframe timeline"><figcaption>G3_keyframe_timeline.png</figcaption></figure>

<h2>G5_graph_stats.png (frontend graph statistics over BA calls)</h2>
<p>One point per BA of gid fe ({dt['n_rows_by_gid_kind']['fe']} in total, x axis as in G2_edge_lifetime).
(1) number of active edges (maximum in the frontend phase {dt['fe_frontend_max_active_edges']} = max_factors, median {dt['fe_frontend_median_active_edges']:.0f}; the maximum over all fe rows, {s['fe_max_active_edges']}, occurs in init), number of inactive edges used by this BA,
and on the right axis the size of the inactive store (rebuilt by replaying edge_rm with store=True and subtracting edges of removed keyframes; it only grows, reaching {dt['fe_frontend_inactive_store']['max']:.0f} at the end of the frontend);
(2) BA window size t1 − t0 (median {dt['fe_frontend_window_size_kf']['median']:.0f}, max {dt['fe_frontend_window_size_kf']['max']:.0f} keyframes) and the number of keyframes touched by active edges;
(3) mean and max kf index span of active edges (max span in the frontend phase {dt['fe_frontend_span_max']['max']:.0f}); (4) the largest edge age in each BA (max {s['fe_max_age']}). Dashed vertical lines mark fe25 / fe50 / fe75 / frontend_end.</p>
<figure><img src="G5_graph_stats.png" alt="graph stats"><figcaption>G5_graph_stats.png</figcaption></figure>

<h2>graph_viewer.html (interactive viewer)</h2>
<p><a href="graph_viewer.html">Open graph_viewer.html</a>: a single file with the data embedded, no network needed. The slider (or left / right arrow keys, Shift = 10 steps) switches to any BA call (all {s['n_rows_checked']} calls, including init, frontend, both backend passes and 182 fill batches),
the drop-down jumps to the 7 key moments or the start of each phase; clicking a node shows its fid, buffer index and all its edges (direction, other fid, span, age, weight_mean, whether added in this step, and the inactive edges used); the selected fid is kept when switching BA calls.
Scroll to zoom, drag to pan, double-click to reset. The legend is the same as G1; orange nodes in the fill graphs are non-keyframes temporarily placed at the end of the buffer, and [f, f] edges are drawn as small loops above the node.
The URL fragment can also point to a view directly, e.g. <code>graph_viewer.html#tag=be1&amp;fid=1500</code> or <code>#call=959</code>.</p>
</body></html>
"""
    (FIG / "index.html").write_text(page, encoding="utf-8")
    print("wrote", FIG / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
