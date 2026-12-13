# NUFR-M3F, ISEC building, 1st floor

Results of the official DROID-SLAM code (commit `2dfd39f`, pretrained weights) on the ISEC 1st floor sequence of the NUFR-M3F dataset ([arXiv 2306.08522](https://arxiv.org/abs/2306.08522)). The runs used the same Windows laptop GPU as the EuRoC and TUM results (RTX 5070 Ti Laptop, 12 GB).

This page covers what we ran, how we measure it, and what we got. It assumes you know how DROID-SLAM works: the frontend sliding-window BA, the global BAs in `terminate()`, and `traj_filler`. It does not assume you have read the NUFR-M3F paper.

## Summary

- **Recommended configuration:** stereo DROID-SLAM with the start-to-end edges removed from the global BA. The end-point error is **0.168 m**, which is 0.26% of the 65 m loop.
- **Monocular, same configuration:** 1.346 m (2.07%). This is about 8× the stereo error, because monocular scale drifts by about 7% along the loop.
- **Loop closure has to be off for this metric.** With original DROID, the global BA connects the last keyframes to the first ones. The end error then collapses to 0.022 m (stereo) or 0.035 m (mono). That number measures how well the loop constraint is satisfied, not drift (Section 2).
- **Skipping global BA entirely** gives 0.214 m (stereo). That is worse than removing only the start-to-end edges, so we do not recommend it.

| Configuration | Global BA | End error (Eq. 1) | % of 65 m |
|---|---|---|---|
| **Stereo, start-to-end edges removed (recommended)** | runs, loop edges removed | **0.168 m** | **0.26%** |
| Stereo, no global BA | skipped | 0.214 m | 0.33% |
| Mono, start-to-end edges removed | runs, loop edges removed | 1.346 m | 2.07% |
| Stereo, original DROID (loop closure on) | runs, all edges | 0.022 m | 0.03% |

---

## 1. Sequence and camera inputs

### The sequence

- NUFR-M3F, ISEC building, 1st floor: one loop around the floor.
- The loop starts and ends in front of the same AprilTag board on a wall.
- 127.5 s at 20 Hz, giving 2551 frames per camera at 720×540.

### Cameras

- The rig has five front cameras in a row, cam0 to cam4, spaced about 0.164 m apart.
- **Stereo:** cam1 (left) and cam3 (right), the pair the dataset paper uses.
- **Monocular:** rectified cam1 only.

### Intrinsics

Official Kalibr calibration, pinhole camera model with radial-tangential distortion. Units are pixels at 720×540.

| Camera | fx | fy | cx | cy | k1 | k2 | p1 | p2 |
|---|---|---|---|---|---|---|---|---|
| cam1 | 893.626 | 893.966 | 376.953 | 266.572 | −0.21272 | 0.18283 | −1.808e−4 | 1.116e−3 |
| cam3 | 890.413 | 890.596 | 370.452 | 281.404 | −0.20385 | 0.13910 | 2.034e−4 | 7.51e−5 |

### Extrinsics

- The Kalibr file gives each camera relative to its neighbour (`T_cn_cnm1`). We chain them: `T_c3_c1 = T_c3_c2 · T_c2_c1`.
- Rotation: 0.32° in total, so the two cameras are close to parallel.
- Translation: (−0.32838, −0.00116, 0.00015) m, which gives a **baseline B = 0.3284 m**.

### Rectification

- Method: `cv2.stereoRectify` with alpha = 0 and zero disparity.
- Rectified pinhole at 720×540: f = 896.640, cx = 374.695, cy = 274.339. The right camera's P[0,3] = −294.438, which equals −f·B.
- Fed to the network at 512×384: `[fx, fy, cx, cy] = [637.611, 637.611, 266.450, 195.086]`.
- Check on 20 image pairs: the median vertical offset of SIFT matches drops from 10.98 px before rectification to 0.32 px after.

### Metric scale for stereo

- DROID's stereo BA hard-codes the left-right translation as 0.1. In `src/droid_kernels.cu`, the stereo case sets `tij[0] = -0.1`.
- So stereo poses come out in units where the baseline is 0.1. We multiply positions by B / 0.1 = **3.284** to get metres.
- Monocular output has no metric scale. Section 4.3 explains how we set it.

### Pipeline settings

- Official `test_euroc.py` stereo pipeline with default parameters, except the input size. We use 384×512 because the default 320×512 is for EuRoC's 752×480 images.
- Every other frame is tracked (1276 frames).
- `traj_filler` then gives a pose to all 2551 frames.

---

## 2. Why loop closure has to be off

### What the metric measures

- The sequence starts and ends at the same place, in front of the same tag board.
- The metric (Section 4) aligns the estimate to ground truth on the first 0.75 s. It then reads off the position error at the last frame.
- With no loop closure, that error is the drift built up over the 65 m loop.

### Where DROID closes the loop

DROID has no separate loop-closure module. The loop is closed implicitly in `Droid.terminate()`:

1. Each of the two global BAs (7 and 12 iterations) builds a fresh factor graph over all keyframes, using `add_proximity_factors(rad=2, nms=2, thresh=24, beta=0.3)`.
2. For every keyframe pair, it computes `video.distance`: the mean optical flow that the pair's relative pose would induce.
3. Every pair with distance ≤ 24 gets an edge, after NMS. **There is no limit on the time gap between the two keyframes.**
4. The last keyframes view the same board from a similar distance (1.3–1.6 m) as the first keyframes. Their pairwise distance is small, so they get edges:

   | Run | Start-to-end pairs per global BA | Start keyframes | End keyframes |
   |---|---|---|---|
   | Stereo | 74 | 0–14 | 120–124 |
   | Mono | 66 and 68 | 0–17 | 121–126 |

5. Each of these edges asks BA to match the board pixels in the last keyframes to the same pixels in the first keyframes. BA then pulls the end of the trajectory onto the start and spreads the correction over the whole loop.

### What this does to the metric

- **The error stops measuring drift.**

  | | Loop on | Edges removed | Ratio |
  |---|---|---|---|
  | Stereo | 0.022 m | 0.168 m | 7.5× |
  | Mono | 0.035 m | 1.346 m | about 38× |

  In mono, the loop edges also hide the scale drift. The two ends are forced together whatever the scale did along the way.
- **The evaluation becomes circular.** The frames used for ground truth at the end see the same board as the frames used for alignment at the start. Loop closure ties exactly those frames together through image correspondences. A small end error then mostly says that BA satisfied its own constraint.
- **The number falls below what the ground truth can resolve.** At about 2 cm, the result moves with ground-truth details. An earlier variant of the tag PnP changed the loop-on stereo result from 0.022 m to 0.050 m (Section 4.5).

So the end error is only a drift metric when the estimator has no start-to-end constraint.

---

## 3. Recommended configuration: remove the start-to-end edges from global BA

### The change

After tracking finishes, add one line to `FactorGraph.add_proximity_factors`, right after `d[d > 100] = np.inf`:

```python
d = _drop_far(self.video, ii, jj, d, thresh)   # candidate pairs whose keyframe timestamps differ by > 60 s get d = inf
```

### What it leaves unchanged

- **Frontend:** it only connects keyframes within a 20-keyframe window. Keyframe selection is identical to original DROID: 125 keyframes for stereo, 127 for mono, with the same timestamps.
- **Both global BAs still run** with every local proximity edge.
- **Stereo left-right edges `(i, i)`** have zero time gap, so they are unaffected.
- **`traj_filler`** is unchanged.

### What it removes

- Exactly the start-to-end pairs listed in Section 2, and nothing else.
- **The 60 s threshold is not sensitive.** In both runs, the longest kept edge spans 10.3 s and the shortest removed edge spans 113.8 s. Any threshold between about 10 s and 113 s gives the same graph.

### Why not skip global BA instead

- Skipping it removes the loop edges too. It also removes all the long-range consistency that global BA adds between keyframes further apart than the frontend window.
- The result is worse: 0.214 m versus 0.168 m.
- Removing only the start-to-end edges keeps DROID's own global refinement and switches off just the loop constraint.

---

## 4. Metric

### 4.1 Ground truth from the AprilTag board

**The board**

- One printed sheet with two tag36h11 tags, 0.184 m apart along the board's y axis.
- The tag size had to be measured.

**Tag size**

- We used frames where both tags are visible and the 8 corners are within 3 m on average.
- In those frames, we triangulated the corners from every front-camera pair that sees the board, using the Kalibr camera chain.
- All 10 pairs were usable, with baselines from 0.163 to 0.656 m. Every pair's median is within 0.71% of the overall median.
- Result: **tag edge = 144.69 mm**.

**Per-frame pose (cam1 only)**

1. RANSAC.
2. IPPE closed-form solution on the inliers, then Levenberg-Marquardt refinement.
3. Re-select inliers at 2 px, and repeat step 2 until the inlier set stops changing.
4. Compare against the all-8-points hypothesis.

Plain RANSAC + LM sometimes lands on the mirrored planar solution for far frames.

Result: 257 frames, each with all 8 corners as inliers. Reprojection RMSE is at most 0.42 px on the start segment and 0.18 px on the last frame.

**Board frame:** the origin is at the centre of one tag. Ground truth is cam1's position in this frame, in metres. The metric uses positions only.

| Segment | Frames | Role |
|---|---|---|
| start | 16 | first 0.75 s, 1.28–1.29 m from the board; used for alignment |
| end | 168 | back at the board; the 94 frames within 3 m set the mono scale |
| other | 73 | 114–119 s, about 6 m from the board; not used |
| final frame | 1 | last cam1 frame (t = 1678810056527021388), 1.56 m from the board; the error is read here |

**Matching:** trajectory rows and ground truth share the image timestamps in nanoseconds, so they are matched exactly, with no interpolation.

**Independent scale check**

- A Sim(3) fit of the stereo trajectory to the end segment gives scale 0.997.
- The tag size and the stereo baseline are independent metric sources. They agree to 0.3%.

### 4.2 Stereo: end error after start alignment (Eq. 1 of the dataset paper)

Notation: S is the 16 start frames, f is the final frame, p̂ is the estimated camera centre and p is the ground truth.

1. Align with an Umeyama SE(3) fit on S, without scale: (R, t) = argmin Σ_{k∈S} ‖R p̂_k + t − p_k‖².
2. End error: E = ‖R p̂_f + t − p_f‖.
3. Also report E / 65 m, using the loop length given by the dataset paper. Our stereo path is 72.3 m long.

### 4.3 Mono: fix the scale first, then Eq. 1

**(ii) End-segment scale (main)**

1. Fit Sim(3) on the 94 end frames within 3 m of the board and keep only the scale s: 3.751 m per DROID unit.
2. Scale the whole trajectory by s.
3. Apply 4.2.

**(i) Start-segment Sim(3) (reference only)**

- Fit Sim(3) directly on the 16 start frames.
- The start segment is almost a straight 0.15 m line: position singular values 0.173 / 0.022 / 0.0096 m, and only 4.7° of rotation. That is too little to fix a scale.
- (i) comes out 0.25–0.27 m higher than (ii).

**Limitation:** mono scale drifts along the loop (Section 5), so any single scale is a compromise. (ii) uses the local scale near the end point.

### 4.4 Metrics we do not use

**Whole-trajectory ATE against a LiDAR reference**

- We built a LiDAR reference ourselves with KISS-ICP and one loop edge. It is not dataset ground truth.
- The LiDAR-to-cam1 lever arm could only be read off a rig drawing.
- The numbers from that comparison (mono 0.200 m, stereo 0.095 m SE(3) / 0.063 m Sim(3)) also came from loop-closure-on runs. We discard them.
- An earlier version of this page showed that LiDAR reference and a loop-closure-on monocular `demo.py` run. Both have been removed. They remain in this branch's git history.

**One Sim(3) fit on start and end together**

- All tag ground-truth frames lie within a few metres of the same board, and the 65 m loop is not in the fit.
- So the scale depends on how the frames are chosen and weighted. For mono it ranges from 1.61 to 4.39.
- The fit also uses scale to absorb the start-to-end gap, which is the very quantity we want to measure.
- The problem is ill-conditioned, so we do not use it.

### 4.5 Resolution

- The start segment is short and nearly straight, so rotation about the direction of motion is only weakly constrained.
- An earlier PnP variant moved the loop-on stereo result from 0.022 m to 0.050 m.
- Treat differences of a few centimetres as noise. Differences of a decimetre or more (0.17 / 0.21 / 1.35 m) are real.

---

## 5. Results in detail

Each configuration was run once. All runs completed with a finite pose for every one of the 2551 frames.

| Configuration | Keyframes | End error | % of 65 m | End-segment scale | Path length |
|---|---|---|---|---|---|
| **Stereo, start-to-end edges removed** | 125 | **0.1679 m** | 0.258% | 0.9974 | 72.3 m |
| Stereo, no global BA | 125 | 0.2142 m | 0.330% | 0.9964 | — |
| Mono, start-to-end edges removed | 127 | (ii) **1.3461 m** / (i) 1.5994 m | 2.071% / 2.461% | 3.751 m/unit | 67.3 m (scaled by (ii)) |
| Mono, same, re-run with `--upsample` | 127 | (ii) 1.3321 m / (i) 1.6025 m | 2.049% / 2.465% | 3.763 m/unit | — |
| *Stereo, original DROID (loop closure on)* | 125 | *0.0224 m* | *0.035%* | 0.9967 | 72.3 m |
| *Mono, original DROID (loop closure on)* | 127 | *(ii) 0.0352 m* | *0.054%* | 4.036 m/unit | — |

The italic rows are for contrast only (Section 2).

### Stereo

- The metric scale is right: the end-segment scale is within 0.3% of 1.
- Removing only the loop edges beats skipping global BA by 4.6 cm (0.168 vs 0.214 m).
- For reference, the dataset paper reports 0.666 m for DROID-SLAM stereo on this floor but does not give its configuration. We report our numbers as measured.

### Mono

- Mono with loop edges removed is 8.0× the stereo error.
- Using the stereo trajectory as a reference shows why.
  - A whole-trajectory Sim(3) fit gives scale 4.102 and ATE RMSE 0.411 m. The final frame is off by 1.07 m.
  - Fitted piecewise along the loop, the local scale falls from 4.15–4.21 at the start to 3.86–3.89 at the end, about 7%.
  - Without loop edges, nothing pulls the scale-drifted end back to the start.
- These figures come from a separate analysis, not from a scripted run. They explain the gap but are not used as a metric.

### Repeatability

- The two mono runs have the same 127 keyframe timestamps and differ by about 1% in end error.
- Stereo has not been repeated.

---

## 6. Visualisations

All of these use the start-to-end-edges-removed runs.

| Content | File |
|---|---|
| Top view of both trajectories, aligned at the start (the mono loop is visibly smaller: scale drift) | `figures/F1_traj_topview_mono_vs_stereo.png` |
| Zoom on the end point: ground truth vs both estimated ends, with the Eq. 1 errors (0.17 m / 1.33 m) | `figures/F2_end_error_mono_vs_stereo.png` |
| Mono mapping video | `videos/V2_nufr_mono_noloop_mapping.mp4` |
| Mono mapping video with start/end magnifier | `videos/V2_nufr_mono_noloop_mapping_zoom.mp4` |
| Stereo mapping video with start/end magnifier | `videos/V3_nufr_stereo_noloop_mapping_zoom.mp4` |

The point clouds behind the videos (mono 9.11 M points in DROID units, stereo 9.15 M points) are not included. They are about 250 MB each, too large for GitHub.

- **About the two figures:**
  - Both use the mono re-run trajectory. Its end error is 1.33 m, versus 1.35 m for the first mono run.
  - Each figure has a sidecar `.json` with every plotted coordinate.
  - In the top view, the white box behind the "Start" label hides most of the last 0.5 m of the mono line. The end-point zoom shows that region.
- **Point-cloud filtering** is the same as the official visualizer: depth-filter threshold 0.02, at least 2 consistent views, and disparity > 0.25 × the mean. The clouds are levelled using the plane through the camera centres.
- **Do not compare the two magnifier videos by the size of the gap on screen.** The magnifier is normalised per video: about 2.6× for mono and about 7.7× for stereo. Use the numbers in Section 5 instead.
- **Known cosmetic issues:**
  - In both magnifier videos, the box drawn in the main view is about 2.4× smaller than the area the magnifier actually shows.
  - In some orbit views of the stereo video, the title overlaps the point cloud. The mono video is drawn the same way, so it may show this too.

---

## 7. Limitations

- Each configuration ran once. The only repeat is the mono pair.
- Ground truth exists only at the start and end of the loop, so the metric says nothing about where along the loop the drift builds up.
- Percentages use the dataset paper's 65 m loop length, so they are comparable with the paper. Our own trajectory is about 72 m.

## 8. Files

### In this folder

All paths are relative to this folder unless they say otherwise.

| Content | Path |
|---|---|
| All end errors in one table | `metrics.csv` |
| Tag ground truth: cam1 pose in the board frame for 257 frames, with segment labels | `ground_truth/gt_poses.csv` |
| Tag-size measurement, per camera pair | `ground_truth/tag_size.json` |
| Tag-size evidence figure | `ground_truth/tag_edge_by_pair.png` |
| First and last frames with the PnP board axes | `ground_truth/board_start_end.png` |
| Stereo, edges removed: trajectory in metres / in DROID units | `stereo_noloop/traj_metric.tum`, `stereo_noloop/traj_est.tum` |
| Mono, edges removed (main mono metric): trajectory in DROID units | `mono_noloop/traj_est.tum` |
| Mono re-run (the source of the mono videos): trajectory in DROID units | `mono_noloop_rerun/traj_est.tum` |
| Edges of both global BAs, kept and removed | `backend_edges.json` in each trajectory folder |
| Mono vs stereo figures: top view, end-point zoom (with coordinate sidecars) | `figures/F1_traj_topview_mono_vs_stereo.png`, `figures/F2_end_error_mono_vs_stereo.png` |
| Mono mapping video | `videos/V2_nufr_mono_noloop_mapping.mp4` |
| Mono mapping video with start/end magnifier | `videos/V2_nufr_mono_noloop_mapping_zoom.mp4` |
| Stereo mapping video with start/end magnifier | `videos/V3_nufr_stereo_noloop_mapping_zoom.mp4` |
| Contact sheet and render settings for each video | `videos/*_strip.png`, `videos/*.json` |
| Stereo rectification config | `reproduction/configs/T-026_nufr_isec_cam1_cam3_stereo.json` (from the repository root) |

**Trajectories** are in TUM format (`t x y z qx qy qz qw`, camera-to-world), one row per frame for all 2551 frames. The timestamps are the image timestamps in seconds.

**`metrics.csv` columns**

| Column | Meaning |
|---|---|
| `scale` | the end-segment Sim(3) scale: about 1 for stereo, which checks the metric scale; metres per DROID unit for mono |
| `mono_scale_method` | (ii) `end_segment` or (i) `start_sim3`, as in Section 4.3 |
| `end_error_pct_of_65m` | the end error as a percentage of the 65 m loop |
| `source_run` | our internal ID of the run |

**`backend_edges.json`** has one entry per global BA call (7 and 12 steps):
- `edges`: the kept edges, as `[i, j, stream_index_i, stream_index_j]`;
- `removed`: the removed start-to-end pairs, as `[i, j, stream_index_i, stream_index_j, distance]`.

### Not included

- **Full-resolution reconstructions and point clouds:** 170–250 MB each, too large for GitHub.
- **Trajectories of the no-global-BA and loop-on runs.** Their end errors are in `metrics.csv`.
- **Scripts for these runs:** the stereo rectification, the edge-removal patch, the evaluation and the videos. `reproduction/scripts/` only has the earlier NUFR scripts (T-021 to T-027).

The camera images in the videos and figures come from the NUFR-M3F dataset; their use is subject to the dataset's licence.
