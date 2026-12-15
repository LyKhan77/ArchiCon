# Progres eksekusi — 26 Oktober 2026

### New camera defaults on the three short videos — 14 December 2026

Each video ran as a new job with the default settings of `86b3482`. The audit and the LingBot path were reused from the earlier `hyb-*` job; everything from the cameras on was computed again. Each new job was compared with the earlier job of the same video.

| | Workshop `hyb2-workshop` | lantai3 `hyb2-lantai3` | lantai2 `hyb3-lantai2` |
|---|---|---|---|
| Frames placed | 167 / 167 | 306 / 306 | 381 / 381 (before 259 / 362, one group refused at its junction) |
| Unverified pixel share | 3.7% → 0 | 1.4% → 0 | 27% → 0 |
| Path breaks | — | 4 → 0 | 4 → 0 (largest step 0.88 → 0.25) |
| Floaters median / p90 | p90 20% → 11% | — | 5.9 / 54.5% → 3.0 / 14.4% |
| Stacking at equal limits | — | 3.9% → 2.0% (limit 0.45) | 2.4% → 0.5% (limit 0.17); 10.9% → 2.9% at 4 × the limit |

- `hyb2-workshop` and `hyb2-lantai3` ran with match ratio 0.85, before `de9f4f1`. `hyb2-lantai2` ran with the same settings and is wrong: 56.8–68.9 s came out at 10 times the scale. `hyb3-lantai2` ran with the fixed defaults (ratio 0.8 and the camera jump check).
- Cameras in `hyb3-lantai2`: all 381 frames in one world. The frames shared with the earlier groups agree within 0.04–0.08% of the extent and 0.2–0.3°. The fastest camera step is 1.5 times the median. 329 of 381 frames agree with the LingBot path, RMS 5.8% of the extent.
- The world of `hyb3-lantai2` is 3.5 units high against 1.7–2.0 elsewhere, at the end walked between 48 and 82 s. The extra surfaces lie beside the walk: 82% of the surface below the floor and 70% of the surface above the ceiling have no normal floor or ceiling above or below them. No camera walks over them. This looks like an open stairwell, not a second copy. The earlier job did not place the 23 frames that see this part.
- Eight frames were dropped for unreliable depth (66.5–68.2 s, 89.1 s and 114.0–114.1 s).
- Browser check of `hyb3-lantai2/v001`: one world with 381 cameras, no console errors.
- Server: after maintenance on 11 December, Secure Boot rejected the NVIDIA module until the machine's signing key was enrolled. Kernel crashes and restarts on 14 December held the run back; the firmware logged a hardware error. Another service took the earlier GPU, so the machine profile now names a free GPU. The limits are unchanged.

### Long video: the recording is usable — 11 December 2026

**User on `hyb-panjang-e2/v002`:** "getting better", with jumps and noise left; after `hyb-panjang-e4/v002`: "bagus banget hasilnya sangat better". The earlier advice to re-record was wrong: the camera settings were the limit.

**Camera trials** (CPU, same 654 keyframes; loop detection, quadratic overlap and frozen intrinsics unless noted):

| Settings | Keyframes in the largest world | Registered |
|---|---|---|
| Pipeline default (no loop detection) | 92 | 479 |
| E2: 4,096 points, contrast threshold 0.0067 | 211 | 355–412 |
| 8,192 points, threshold 0.002 | 388 | 519 |
| The same at 1,600 px | 401 | 487 |
| 12,000 points, threshold 0.001 | 384 | 515 |
| 8,192 points, 0.002, match ratio 0.85 | 435 | 518 |
| The same + 666 helper frames (6 fps, hand-picked stretches) | 564 | 594 |
| **E4: helper frames at 10 fps where neighbours share under 100 matches (495)** | **571** | **611** |

- The variants agree with each other within 0.4% of the world's extent on nearly every stretch (0.9% at worst between E4 and the hand-picked trial, apart from one frame the trial had wrong).
- E4: fastest camera step 1.6 times the median, camera heights within 0.02 units (RMS) of a plane over a 13-unit walk.

**Deliveries of `hyb-panjang-e4`** (stacking in `hyb-panjang-e2` units):

| | e2/v002 | e4/v001 | e4/v002 | e4/v003 | e4/v004 |
|---|---|---|---|---|---|
| Change | — | E4 cameras | + loop rule | + depth scale | + unreliable depth |
| Frames placed | 211 | 571 | 571 | 571 | 571 |
| Unverified pixel share | 32.8% | 2.1% | 1.7% | 1.4% | 1.1% |
| Path breaks | 120 | 26 | 26 | 25 | 24 |
| Floaters median / p90 | 3.1 / 14.7% | 7.1 / 31.1% | 3.3 / 19.5% | 3.1 / 23.9% | 3.1 / 22.6% |
| Stacking within 0.3 / 1.6 | 1.7 / 15.5% | 2.8 / 12.5% | 1.6 / 7.2% | 1.6 / 8.7% | 1.5 / 7.9% |
| World height | 3.2 | 3.1 | 2.8 | 3.4 | 2.7 |
| S06H_fuse peak RSS | 5.48 GiB | 5.81 GiB | 5.34 GiB | 5.37 GiB | 5.88 GiB |

- `v004` against `v002`, mean floater share per stretch: better at 62–73 s (10% against 24%) and 165–175 s (1% against 15%), worse at 148–165 s (15% against 4%) and 175–186 s (22% against 4%). In the last one the COLMAP points disagree with the depth's shape by 12–16%, so one scale cannot fix it.
- The fusion is close to the 6 GiB host limit. A longer video may stop there.
- The path breaks left are at 40–47, 60–62, 73–74, 139–149 and 155–157 s, where no camera was found.

### Long video with loop-linked cameras — 11 December 2026

**User review of the four tours.** lantai2, workshop and lantai3 are acceptable. The long video is still broken: areas are misplaced and noisy. The user approved one test of the E2 camera settings (loop detection, quadratic overlap, frozen intrinsics) on it, with an audit. Job `hyb-panjang-e2` reuses the audit and the LingBot path of `hyb-lantai3-panjang` and the cameras `hyb-panjang_E2_camera_A001`.

**Cameras.** 4 components (211 / 100 / 23 / 21 frames, 355 of 654) instead of 20 (479 frames, largest 92). Loop links checked by depth reprojection, with deliberately shifted poses as the control:
- 3–23, 190–207 and 215–246 s agree (43–56% of overlapping pixels within 5%, 1–2% contradictions) and agreement falls with the shift. They are real revisits.
- 121–128 and 158–164 s agree with each other; their link to the rest is weaker.
- The LingBot path fits the whole 211-frame component within 1.8% of its extent over 3–246 s. So the length of the video (keyframe interval 16) is not a main cause of the misplacement.

**Bug found.** Delivery `v001` had the 100-frame group at 63–110 s about 12 units off in a world about 10 units across. Frames between two placed areas were blended between the nearest placed frame on each side, and LingBot's pose of the frame at 121.2 s is turned by 88°. Fixed in `6f5f51f` (bridges) and `4e54c96` (fusion). Bridge poses of the other three jobs do not change.
- Checked by hiding known COLMAP frames and carrying them: on the long video the 90th-percentile position error falls from 1.07 to 0.64 units at 25 s gaps; workshop and lantai3 are unchanged; on lantai2 it rises from 1.05 to 1.13 at 10 s gaps and is unchanged at longer ones.
- A first attempt (dropping anchors by LingBot position error) moved lantai2 and lantai3 frames by up to 1.3 units and was not kept.

**Result** (distances in `hyb-panjang-e2` units, stacking at equal limits):

| | `hyb-lantai3-panjang` | `hyb-panjang-e2/v001` | `hyb-panjang-e2/v002` |
|---|---|---|---|
| Frames placed by COLMAP | 124 | 211 | 211 |
| Unverified pixel share | 58.8% | 29.9% | 32.8% |
| World height (1–99% of vertices) | 9.9 | 8.4 | 3.2 |
| Largest camera step between frames | 7.7 | 12.9 | 6.3 |
| Stacking within 0.3 / 1.6 | 1.5% / 11.6% | 1.5% / 13.4% | 1.7% / 15.5% |
| Floaters median / p90 | 2.6% / 14.6% | 2.6% / 14.4% | 3.1% / 14.7% |

- Placement is better; noise is not. The `stacking` values in the fusion reports use each job's own limit and cannot be compared between these jobs.
- At 23–39 s `v002` is worse than `v001`: ICP no longer accepts those 35 frames, and their path turns 11° (against 1°) away from an independent COLMAP fragment.
- 39–79 s has no placed frames in view to check it against. Review is pending.

**Open observation.** The junction gate compares neighbouring frames of two groups however far apart in time they are. Here they were 11–40 s apart, so it demoted the 100-frame group on views that never overlapped. Not changed.

### Hybrid pipeline validation — 10 December 2026

Fresh end-to-end runs of the shipped `configs/pipeline.yaml` on branch `feat/hybrid-pipeline`. Every job ended in one component `world` and a delivery; quality review is pending with the user. "Experiment" is the approved or latest scaffold attempt of the same video (lantai2 `phase3-012`, workshop `phase3-005`, lantai3 `phase3-013`).

| | lantai2 | workshop | lantai3 | long video |
|---|---|---|---|---|
| Job | `hyb-lantai2-e2` | `hyb-workshop-sc1` | `hyb-lantai3-pt1` | `hyb-lantai3-panjang` |
| Frames | 381 | 167 | 306 | 654 |
| Placed by COLMAP (experiment) | 259 (362) | 147 (148) | 279 (283) | 124 |
| Path breaks (experiment) | 4 (4) | 0 (1) | 4 (0) | 6 |
| Unverified pixel share (experiment) | 27.0% (0%) | 3.7% (2.5%) | 1.4% (0.6%) | 58.8% |
| Path-only frames (pose-only + low-detail) | 11 | 3 | 0 | 95 |
| Stacking (experiment) | 0.5% (5.4%) | 0.2% (0.2%) | 0.4% (0.4%) | 10.4% |
| Floaters p90 (experiment) | 0.54 (0.51) | 0.20 (0.13) | 0.10 (0.09) | 0.15 |
| Top-down coverage (experiment) | 0.305 (0.296) | 0.205 (0.199) | 0.347 (0.340) | 0.320 |
| Viewer triangles (experiment) | 2.78 M (2.82 M) | 1.65 M (1.77 M) | 2.77 M (3.09 M) | 2.89 M |
| HTML | 77.0 MB | 48.1 MB | 77.1 MB | 82.3 MB |
| S02T keyframe interval | 16 | 8 | 8 | 16 |
| S02T peak RSS / GPU | 5.30 / 13.91 GiB | 5.26 / 9.22 GiB | 5.30 / 12.97 GiB | 5.31 / 13.91 GiB |
| S06H_fuse peak RSS / GPU | 4.63 / 4.72 GiB | 2.20 / 1.13 GiB | 4.73 / 5.66 GiB | 5.46 / 5.66 GiB |

- **Runner limits** (6 GiB RSS, 14 GiB GPU) were not changed.
- **lantai2** differs most. The approved experiment used a special camera run (loop detection + quadratic overlap) with one 362-frame component; the shipped camera stage splits the video at 55–57 s (259 + 103 frames). The first part fails the junction gate and is carried by the LingBot path alone.
- **The long video** is delivered with its limits named, as designed, but is poor: COLMAP registers 479 of 654 frames in 20 fragments, only 124 frames are placed, 59% of the fused pixels are unverified and 10% of the surface is stacked. Re-recording stays the advice.
- **Determinism.** Placement was run three times on the same inputs for lantai2, lantai3 and the long video: the accepted and rejected groups are the same every time. Poses are identical on lantai2 and the long video and differ by at most 0.009 units on lantai3, below one TSDF voxel (0.013).

**Bugs the runs found, all fixed with the limits unchanged:**

| Symptom | Cause | Fix |
|---|---|---|
| S02T over 6 GiB RSS (lantai2) | PyTorch warmed about 20 unused compile processes: an 11 GiB tree around a 3.3 GiB stage | `e201f82`: workers off; depth head dropped (poses bit-identical) |
| S02T over 6 GiB RSS (long video) | The vendor loader holds every uncropped frame, then copies them all | `9234136`: frames loaded 16 at a time |
| S06H_fuse aborts, "No block is touched" | A frame whose pixels are all owned by other frames | `eb61ebd`: the frame is skipped |
| S06H_fuse CUDA out of memory | Growing the TSDF grid holds several copies; Open3D 0.19 also crashes extracting more than 262,144 blocks | `09ea2a9`: full-size grid; voxels 25% larger until the mesh fits |
| S06H_fuse over 6 GiB RSS (long video) | Depth and colour of 530 bridges kept through the mesh checks | `58b19e9`: released once the mesh is built |

**Open observation.** The GPU mesh extraction (`weight_threshold=1.0`) drops surfaces seen by only one frame, in the approved tours too. Not changed: lowering it may fill holes but add floaters.

### LingBot-Map v2 alone, and closing the v2 path — 7 December 2026

**User request.** Test LingBot-Map v2 without COLMAP and without DA3: v2 poses, v2 depth, nothing else.

**Server incident.**
- The first full-v2 run used a CPU TSDF over 654 frames with no host RAM guard.
- During that run the shared server stopped responding (journald watchdog timeout at 11:47) and was rebooted (up again at 12:10).
- The most likely cause is host RAM exhausted by that TSDF. Process logs were lost, so this is not proven.
- Fixes:
  - `ddcaba0`: every experiment script starts the host RAM watchdog used by pipeline stages. It refuses to start below 8 GiB free and exits with code 70 below 2 GiB.
  - `ddcaba0`: the LingBot TSDF now runs on the GPU under the GPU lock.
  - `625b8cb`: fixes the watchdog import order in v2 inference.
- The guarded GPU TSDF at voxel divisor 100 then hit a CUDA OOM and stopped safely; divisor 50 fits. MemAvailable stayed around 35 GiB.

**Full v2 results** (`infer-003` with depth, `fuse-001`; long video `fuse-003`):

| Job | Inference | GPU peak | Mesh | Tour |
|---|---|---|---|---|
| workshop | 38.9 s | 12.69 GiB | 9.5 M tri | 107.6 MiB (over budget; test only) |
| lantai3 | 47.6 s | 12.69 GiB | 35.5 M tri | 77.2 MiB |
| lantai2 | 59.0 s | 12.69 GiB | 27.1 M tri | 66.3 MiB |
| long video | 113 s | 12.69 GiB | 12.1 M tri | 55.7 MiB |

- Top-down coverage is 0.51–0.58 and colours are normal.
- The user's verdict: all rough and very noisy.

**Why v2 is worse than its demo.**
- v2 depth with v2's own poses on lantai3: 69.5 / 44.9 / 20.0% of pixels agree within 5% at frame gaps 1 / 3 / 10. DA3 with COLMAP poses on the same video: 96.7 / 92.5 / 82.0%.
- The demo viewer (`demo.py`) shows filtered sparse points, not a mesh:
  - `conf_threshold` 1.5, an absolute value;
  - `downsample_factor` 10.
- Our v2 confidence has a median of 1.21 (p10 1.00, p90 2.89), so the demo filter hides more than half the pixels. Our TSDF kept all but the lowest 2%.
- The demo scenes are large, textured outdoor sites seen from far away. Indoors at 5–15 m, the same relative error shows as doubled walls.

**Demo-style v2 points** (`99cece3`, `map-001`):
- v2 depth is unprojected with v2 poses and intrinsics, filtered at confidence > 1.5, at stride 2, with at most 3 M points.
- The filter kept 32 / 41 / 73 / 62% of points (workshop / lantai3 / lantai2 / long video).
- No project code changes the geometry: same model and weights, same confidence filter as the demo.

**Decision (user, 7 December 2026).**
- The survey-site recipe is COLMAP + DA3 geometry, with LingBot v1 only to join COLMAP components (`lantai3-pt1-baseline2/phase3-011`).
- The LingBot-Map v2 path is closed, both as a geometry source and as a joining trajectory. It remains available only as a pilot script.
- The long video needs a new recording. No model links 10–20 s stretches of low-detail footage. The capture report now names those stretches.

### Long video (lantai3_part2, 654 frames) and low-detail footage — 7 December 2026

**Chain on v1 (interval 16).** `phase2-005`, `bridge-002`, `phase3-001`:
- 1 world.
- Only `main`, `component_004` and `component_009` stay placed. The other 7 groups become bridges.
- 133 path breaks. At 118 of them LingBot v1's own step exceeds the bound, up to about 9 units between adjacent frames.
- 55% of the fused pixels come from unverified bridges.

**v2 for comparison.** `phase2-006`, `phase3-002`:
- 16 breaks, and v2's own path is locally smooth.
- 37% unverified, but floaters p90 reach 41%.
- The user reviewed both tours: chaotic.

**Fix along the way.** `f4b17f0`: a job without revisit pairs takes its distance scale from the root LingBot fit. Before, fusion stopped with `KeyError 'max_distance'`.

**Root cause in the footage.**
- 6 stretches of 8–20 s (about 75 s of 250 s) hold only low-detail frames.
- Every 60 fps frame there has a Laplacian sharpness around 100, against about 350 near registered frames, with low motion.
- COLMAP splits into 10 components, and LingBot cannot link them.
- 111–121 s is sharp but unregistered: a matching failure.

**User request: 1 + 2.**
- `e8bba66`: the capture report flags low detail against the registered frames.
- `c634acf`: unregistered, low-detail, unverified bridges keep only their pose, and the tour names the ranges.

**Effect.**
- Short videos changed by 1/5/4 frames only:
  - workshop `phase3-005`;
  - lantai3 `phase3-012`: frames 101–102.5 s;
  - lantai2 `phase3-011`: frames 149.5–150.8 s.
- Long video (`phase3-003` v1, `phase3-005` v2): 102 / 70 frames became path-only.
- 272 / 151 unverified bridges remain, most of them frames of demoted COLMAP groups carried frame by frame by LingBot.
- Floaters and breaks are essentially unchanged.
- One v2 fusion attempt failed with an Open3D runtime error that did not reproduce on rerun.

**Rigid demoted groups.** User choice. Commits `a17acdf` and `3ffb899`.
- Long video `phase3-006` (`bridge-004`):
  - 7 groups (301 frames) move rigidly;
  - path breaks 129 → 82;
  - covered within 2 voxels 42% → 46%;
  - but floaters rose: median 2.7% → 5.1%, p90 15.4% → 21.3%;
  - unverified pixels 55%.
  - Several groups still sit offset as a whole.
- lantai3 `phase3-013` (`component_004`, 3 frames) and lantai2 `phase3-012` (`component_003`, 13 frames): metrics unchanged.
- Tours:
  - long video: `phase3-006/tour-002.html`, 82.3 MiB;
  - lantai2: `phase3-012/tour-002.html`, 75.4 MiB;
  - lantai3: `phase3-013/tour-002.html`, 81.6 MiB.

### 3D Survey Site: one world per video — 4 December 2026

**Goal (user).** A walk-through video becomes one 3D world: one traversal from the first frame to the last, no separate areas, delivered as one tour HTML (3D, denah, rough measurement). Approach A: LingBot gives every frame a pose, COLMAP groups snap where they pass the gates, doubtful parts are carried as bridges, and DA3 provides all depth.

**LingBot-Map v2 pilot.** Code at `6d38be3`, weights at `b089a8a9…` (SHA verified), in `.venv-lingbot2`.
- Setup notes:
  - FlashInfer needs `CUDA_HOME=/usr/local/cuda-12.8` (system nvcc is 12.0).
  - `torch.compile` is off because the server has no `python3.11-dev`.
- **Memory is solved.** All four videos ran at keyframe interval 1 with a flat 11.53 GiB peak: 167/306/381/654 frames in 45/61/62/87 s.
- **Accuracy is not.** Main-group Sim3 residual against COLMAP:

| Job | v1 | v2 portrait 288×512 | v2 rotated to landscape |
|---|---|---|---|
| workshop (167) | 3.06% (i8) | 6.21% | 14.74% |
| lantai3 (306) | 1.45% (i8) | 9.77% | 14.61% |
| lantai2 (381) | 3.48% (i16) | 6.41% | 14.91% |
| lantai3_part2 (654) | 3.36% (i16, 13.76 GiB) | 6.44% | 8.93% |

- The convention was checked: inverting the v2 c2w gives the lower residual, and the consecutive relative rotation error is 0.7° median.
- v2 fails the spec rule in both orientations, and LingBot-only poses (approach B) fail too: the residual is 0.8–1.3 units against `sdf_trunc` 0.11–0.33.
- **User decision: v1 + approach A.** The v2 script and venv stay as pilot evidence.

**Never separate (v1).**
- `264d3bc`: when the run-level junction gate fails, the group with the worst junctions is demoted to bridges and placement reruns. Phase 2 records `continuity_speed`.
- `ba3ea56`: a bridge run is carried from both placed anchors, and the disagreement is spread by time.
- `449be26`: bridge depth with too little overlap to test (ICP fitness below the gate's fitness bound) is `unverified`. It is fused only where no kept surface is, and its frames and pixel share are reported.
- `8bd8b4e`: bridges are carried from the nearest trusted frames, placed or ICP-accepted.
  - Before this, an accepted bridge moved about 2 units by ICP while its uncorrected neighbour stayed behind (workshop path step 3.52).
- `c02ce98` and `6a539ba`: the path over every camera is checked against the job's own camera motion.
  - User decision: breaks are flagged and the tour is delivered.
  - Each break is in the fusion report and named in the tour limitations ("Jalur tidak pasti antara frame X dan Y").
- `9b8429b`: the tour has one component; components that failed placement are no longer shown as separate areas.

**Reruns (v1 predictions; one world each).**

| Job | Run | Path | Bridges | Owned vs previous run |
|---|---|---|---|---|
| lantai3 | `phase3-011` (`phase2-016`, `component_004` → bridges) | max 0.52, bound 1.46, no breaks | 18 accepted, 5 unverified (0.9% of pixels) | stacking 0.367% (0.360%), floaters p90 8.97% (10.18%), columns lost 0.57% (1.02%) |
| workshop | `phase3-004` (`phase2-006`) | 1 break at frames 122–123: 1.89 > 1.74, inside an 8 s stretch COLMAP missed | 8 accepted, 10 unverified (2.8%), 1 pose only | stacking 0.24% (0.33%), floaters p90 13.1% (15.9%), covered within 2 voxels 87.3% (90.5%) |
| lantai2 | `phase3-010` (`phase2-014`, `component_003` → bridges) | 4 breaks at frames 376–381: the LingBot i16 path itself jumps after the last placed frame (up to 3.8 units/s vs COLMAP 0.44) | 14 accepted, 4 unverified (0.4%), 1 pose only | unchanged from `phase3-007` (stacking 5.41%, covered 80.1%) |

Tours, each with one component:
- lantai3: `phase3-011/tour-002.html`, 82.2 MiB, divisor 1062.
- workshop: `phase3-004/tour-001.html`, 49.7 MiB, divisor 1112.
- lantai2: `phase3-010/tour-001.html`, 75.9 MiB, divisor 1132.

**Re-measured, not changed.**
- Ownership reach, all revisit pairs against the better-overlapping half:

| Job | All pairs | Better-overlapping half |
|---|---|---|
| workshop | 0.51 | 0.50 |
| lantai3 | 0.18 | 0.17 |
| lantai2 | 0.61 | 0.52 |

  - The trigger for the planned reach fix (1.5×) is not met. lantai2's 4 revisits all overlap only about 2.6%, so filtering cannot help there.
- lantai2 frames 295–310 (doubled wall) are unchanged: free space drops 48% of samples, and 11.7% of rays hit a second layer within reach.

### Fix: joined area placed at the wrong position — 4 December 2026

**What the user reported.**
- In the floor-plan view of lantai2 at interval 16 (`phase3-006`), the joined area sat in the wrong place.
- The camera path crossed over to reach it.

**Cause.**
- Adjacent COLMAP components register 20 frames in common. This holds for lantai2, lantai3 and workshop.
- The base job's S06G alignment validates those shared cameras.
- The scaffold ignored them and placed every component through LingBot alone.
- At interval 16, LingBot put `component_002` several metres from `component_001`, the component it shares frames with.
- Refinement then moved `component_001` 2.5 m onto `main` and left `component_002` behind.
  - The 40 time-adjacent pairs between the two lost all overlap; the path jumped 3–5 m.
- The junction gate counts only pairs that overlap, so the run passed.

**Fixes.**
- `66fb68e`: components joined by validated shared cameras (`build_alignment`, 2% / 3°) form one rigid group with exact transforms.
  - LingBot places each group once; refinement treats it as one body.
  - Each frame keeps its own depth run.
- `fae31ab`: a group stays separate (reason `discontinuous`) when the path would have to jump to it.
  - A time-adjacent pair across groups may lie at most as far apart as the fastest motion inside any group covers in its time gap plus one median frame interval.
  - This catches misplacement where no depth overlap is left.

**Placement after the fix.**

| Job | Groups | Result |
|---|---|---|
| lantai2, interval 16 (`phase2-011`) | `main` + `component_001` + `component_002`; `component_003` | `component_003` (13 frames, first 6 s) is separate: LingBot put it 2.35 m away across 0.82 s. At interval 8 it is 0.07 m. |
| lantai3, interval 8 (`phase2-013`) | `main` + `component_003`; `component_001` + `component_002`; `component_004` | `component_003` now joins through shared cameras; `component_004` is rejected on residual, as before; path max step 0.37 m |
| lantai3, interval 16 | — | Still rejected by the junction gate (8.6% against 96.6%) |
| workshop (`phase2-003`) | `main` + `component_001`; `component_002` | All accepted. The 7.9 m step at 8 s, which bridges fill, was there before. |

- Shared-camera placement agrees better than LingBot followed by ICP, measured in lantai2's overlap window (119–126 s, pairs less than 1 s apart, within 5%):
  - `main` against `component_001`: 87.7% (`phase2-002`: 76.1%).
  - Two depth runs of the same image: 94.4% (`phase2-002`: 76.1%).

**Lantai2 at interval 16 after the fix** (`phase3-007`, `tour-001.html` 80.4 MiB).

| Measure | `phase3-006` (wrong position) | `phase3-007` |
|---|---|---|
| Worlds | 1 | 2 (`component_003` separate) |
| Path steps over 1 m (tour cameras) | 4, largest 5.16 m | 1, 1.36 m (bridges at the end of the video, 1.8 s apart) |
| Second surface at fixed limits (p90) | 0.76% within 0.19 m; 9.2% at 0.19–0.6 m | 0.94%; 10.5% |
| Holes, all frames (median / p90) | 0.3% / 2.8% | 0.8% / 6.8% |
| Holes, frames 1–20 (p90) | 9.2% | 24.8% |

**Side effect on holes.**
- The fuse ownership `reach` is Phase 2's `max_distance`: 3 × the median revisit error × the median depth.
- Before the fix, LingBot placed `component_001` slightly apart from `main`. Frames in their overlap window then zigzagged, and counted as revisits that agreed well, so `reach` was 0.04 m.
- With exact placement, only the real revisits remain: 4 pairs, 2–6% overlap, 3–21% error. `reach` is now 0.61 m.
- Ownership therefore drops more: the kept fraction falls from 0.872 to 0.822. This is open.

### Hardening: LingBot GPU budget, memory lever, placement gate — 3 December 2026

**GPU budget enforced** (`0acb7e1`).
- The allocator is now capped at the budget share of the device, as in the DA3 smoke.
- Before this change, `infer-003` peaked at 15.03 GiB, over the 14 GiB budget; this was only reported.
- Lantai2 (381 frames, interval 8) now stops at 14.01 GiB with an OOM (`infer-004`).

**Memory levers, measured on lantai2 (381 frames).** Phase 2 placement uses the current code; `phase2-007` reproduces `phase2-002` exactly.

| LingBot run | Attention / interval / KV window | GPU peak | Components accepted | Junction agreement (within 5%) | Revisit |
|---|---|---|---|---|---|
| `infer-003` | SDPA / 8 / 64 | 15.03 GiB (over budget) | 3/4 | 73.1% | 75.6% |
| `infer-008` | FlashInfer / 2 / 16 | 13.39 GiB | 4/4 | 34.6% | 67.9% |
| `infer-009` | SDPA / 8 / 32 | 12.15 GiB | 3/4 | 7.0% | 90.6% |
| `infer-010` | SDPA / 16 / 64 | 9.98 GiB | 4/4 | 82.1% | 87.4% |

- FlashInfer preallocates its paged cache for the window. At window 64 it fails at 13.68 GiB at every interval (`infer-005`).
- A smaller KV window fits the budget but breaks placement. The window lever (`3f2bb2a`) was reverted (`cb7ac9f`).
- Kept lever (`52ea2ee`): on OOM the keyframe interval doubles from 8 up to 16. `infer-011` hit the OOM at 8 and finished at 16, peak 9.98 GiB.

**Lantai2 at interval 16** (`phase2-008`, `phase3-006`; not delivered — the user's tour stays `phase3-005`):

| Measure | `phase3-005` | `phase3-006` |
|---|---|---|
| Worlds | 2 | 1 (`component_002` joined) |
| Second surface at fixed limits | 0.43% within 0.19 m; 2.7% at 0.19–0.6 m | same |
| Holes, frames 357–372 (p90) | 10.1% | 4.2% |
| Holes, frames 1–20 (p90) | 3.2% | 9.2% |
| Top-down coverage | 29.85% + 5.55% (separate area) | 31.0% |

**Lantai3 at interval 16** (`infer-005`, `phase2-009`).
- All 5 components are accepted, but junction agreement falls from 77.6% to 17.2%.
- The Sim3 gate is relative to the root fit, and the root fit loosened (0.014 to 0.030).
- New run-level gate (`b7dbb17`): junction agreement within 5% must be at least 0.5 × the job's consecutive-frame agreement.
  - Good runs have a ratio of 0.76–0.87: workshop 0.87, lantai3 0.80, lantai2 0.76, lantai2 at interval 16 0.85.
  - Bad runs have a ratio of 0.07–0.36.
  - `phase2-010` is rejected with "Placement inconsistent: junction agreement 17.2% below 50% of consecutive frames (95.7%)". No poses are written.
  - Lantai2 at interval 16 (`phase2-009`) passes.

**Other changes.**
- Registration whose ICP system is singular is now a failed edge, not a crash (`a59f0eb`). Before, the SDPA window-32 placement crashed with Open3D "Singular 6x6".
- The bridge model size comes from the root S06 report, `backend.multiview_neighbors` (`20f295f`). It defaults to 8 for older reports such as `lantai2-pt1-e2`.
- `docs/TECHSTACK.md` lists LingBot-Map: runtime, revision, Apache-2.0 licence and the memory rules.

**Tests.**
- The local suite passes, and so do the scaffold, LingBot and dense-refine modules on the server.
- The full server suite in one process has 6 failures and 4 errors. These are import-order checks that fail the same way without these changes.

### Blind test: `workshop.MOV` (job `workshop-sc1`), no tuning — 3 December 2026

**Run.**
- Input: `raw_videos/workshop.MOV`, 69 s, 1920×1080 at 59.94 fps, 167 audited frames.
- Settings and code:
  - The default `configs/pipeline.yaml` was used unchanged.
  - The continuity loop check was answered `rejected`: the scaffold places the baseline components, and the loop merge is what stacked layers before.
  - The scaffold code is at `c075347`, with no new code and no per-job values.
- Baseline COLMAP gave 3 areas, with 148 of 167 frames registered.

**Scaffold stages.**
- LingBot `infer-001`: 167 frames in 24.6 s, GPU peak 8.98 GiB (within the 14 GiB budget).
- `phase2-001`:
  - all 3 components were accepted (Sim3 rms_rel 0.026 `main`, 0.023 `component_001`, 0.007 `component_002`);
  - 5/5 junctions and 10/15 loops were kept;
  - reach is 0.744 m.
- `bridge-001`: 19 frames COLMAP missed, in one run (tour frames 111–129). 8 were accepted (fitness 0.51–1.0); 11 failed the gate.
- `phase3-001`: the S06 parameters follow this larger room, giving voxel 4.1 cm and sdf_trunc 33 cm.

| Measure | Baseline (`main` / `component_001` / `component_002`) | Scaffold `phase3-001` |
|---|---|---|
| Worlds in the tour | 3 | **1** (148 placed + 19 bridge cameras) |
| Stacking | 0.55% / 0.33% / 0.03% | 0.35% (control 0.34%) |
| Visible holes, all cameras (median / p90) | — | 0.1% / 0.4%; worst block (frames 120–136, bridges) 0.4% / 1.2% |
| Floaters (median / p90) | — | 1.95% / 15.9% (control 3.2% / 17.0%) |
| Control covered within 2 voxels | — | 90.5%; top-down columns lost 0.6% |
| Mean RGB | 0.475 / 0.472 / 0.435 (`main`) | 0.457 / 0.452 / 0.408 |

**Tour.**
- `tour-001` at divisor 757 is 41.9 MiB.
- `divisor_for_budget` gives 1111.6, and `tour-002` is 46.0 MiB.
- Detail is bound by the fusion voxel (4.1 cm), not the HTML budget.

**Reading.**
- Without tuning, the three baseline areas join into one world, and every audited frame is in the tour.
- Stacking is at the control level.
- Quality is unassessed; the user's visual review is pending.
- Tour: `workshop-sc1/phase3-001/tour-002.html`.

### Phase 3e: gap frames of rejected components become bridges; chained bridge model (`27b5cdb`) — 3 December 2026

**From the user's review** (lantai3 `phase3-009`, lantai2 `phase3-004`):
- The holes left were where only bridge frames, or only a rejected component, saw the space:
  - the lantai3 entrance (tour frames 1–10);
  - lantai3 frames 238–246 (only in `component_003`);
  - lantai2 frames 356–361 (only in `component_002`).
- Frames of a rejected component were never bridged, because they had S05 depth. They stayed as LingBot cameras without depth.
- The entrance bridges were checked only against the 8 nearest placed frames, which barely see the entrance, so 5 of 10 were rejected.

**Change.** Both rules are adaptive: no per-job values.
- Bridge frames are the LingBot frames that no *accepted* component placed (`bridge_frames`).
- Bridges are checked nearest-to-placed first. A bridge's model is the `MODEL_NEIGHBOURS` frames nearest in time among the placed frames and the bridges accepted so far (`bridge_order`, `bridge_model`).
- The gate's reference stays the placed frames' own agreement.

Visible holes below are the share of rays (stride 8) that hit no mesh, over every tour camera (placed, bridge and LingBot). This is a different set from the placed-camera figure in the previous section.

| Job | Run | Bridges accepted | Visible holes, all cameras (median / p90) | Range | Range before → after (median / p90) | Floaters | Stacking | Top-down coverage |
|---|---|---|---|---|---|---|---|---|
| lantai3 | `phase3-009` → **`phase3-010`** (`bridge-005`) | 8/20 → 17/27 | 0.8% / 8.5% → 0.7% / 8.0% | frames 1–10 | 26% / 47% → **10.5% / 17%** | 2.45% / 10.2% (unchanged) | 0.38% → 0.36% | 32.8% → 33.2% |
| | | | | frames 238–253 | 33% / 61% → 29% / 58% | | | |
| lantai2 | `phase3-004` → **`phase3-005`** (`bridge-004`) | 2/6 → 10/12 | 0.3% / 3.0% (unchanged) | frames 357–372 | 2.7% / 83% → **3.0% / 10%** | 3.9% / 49% (unchanged) | 0.41% | 29.3% → 29.9% |

**Reading.**
- The lantai2 gap is closed by bridges.
- The lantai3 entrance holes are more than halved.
- The lantai3 `component_003` gap improves only a little: most of its bridges fail the gate (fitness 0–0.37 against 0.7–0.9 for the accepted ones). The gate held.
- Tours: `lantai3-pt1-baseline2/phase3-010/tour-001.html` (88.6 MiB) and `lantai2-pt1-e2/phase3-005/tour-001.html` (60.1 MiB).

### Second chance for components that failed placement (`0ae6f58`, `69c1ff2`)

**Method.**
- Components rejected for their Sim3 residual join refinement as candidates, at their LingBot placement.
- A candidate is accepted when the agreement of its time-adjacent junctions after refinement reaches the agreement between already accepted components. Otherwise the run repeats without it.
- Components on another DA3 grid (lantai3 `component_004`, 756×434) are resampled for the placement metrics only.

| Job | Candidate | Fit RMS / gate | Junction after refinement | Reference | Result |
|---|---|---|---|---|---|
| `lantai3-pt1-baseline2` (`phase2-006`) | `component_003` (tour frames 239–253) | 5.0% / 4.3% | 5.2% (42 pairs) | 81.7% | rejected |
| `lantai3-pt1-baseline2` | `component_004` | 4.9% / 4.3% | 28.5% (2 pairs) | 81.7% | rejected |
| `lantai2-pt1-e2` (`phase2-002`) | `component_002` | 5.75% / 3.7% | 24.5% (40 pairs) | 69.8% | rejected |

**Reading.**
- Rigid ICP from the LingBot placement cannot close these junctions. The placement error of a rejected component (about 5% of the trajectory extent) is larger than the ICP reach.
- Its LingBot track may itself be off there: the pilot fit gave `component_003` a 9.6% RMS.
- The components stay separate, and the gate kept them out rather than stacking them.
- Reruns `phase3-008` (lantai3) and `phase3-003` (lantai2) equal the earlier meshes.

**Global registration of the candidates** (`78dd1fa`, `138ba5b`): FPFH + RANSAC (rigid), then ICP; voxel = half the Phase 2 reach. The second-chance gate is unchanged.

| Job (run) | Candidate | Target | RANSAC / ICP fitness | Junction after | Reference | Result |
|---|---|---|---|---|---|---|
| lantai3 (`phase2-007`) | `component_003` | 236 frames around its path | 0.45 / 0.48 | 8.8% | 81.6% | rejected |
| lantai3 (`phase2-007`) | `component_004` | 99 frames | 0.63 / 0.65 | 29.9% | 81.6% | rejected |
| lantai2 (`phase2-003`) | `component_002` | 227 frames | 0.72 / 0.68 | 38.3% | 70.5% | rejected |
| lantai3 (`phase2-008`) | `component_003` | 82 time-adjacent frames | 0.31 / 0.37 | 13.1% | 82.7% | rejected |
| lantai3 (`phase2-008`) | `component_004` | none within its 0.4 s window | — | 1.6% | 82.7% | rejected |
| lantai2 (`phase2-004`) | `component_002` | 79 time-adjacent frames | 0.53 / 0.67 | 38.3% | 70.4% | rejected |

**Reading.**
- Global registration does not bring these components to the junction agreement of the accepted ones.
- With a building-wide target, RANSAC can lock onto a look-alike room in this repetitive interior.
- With a time-adjacent target, the overlap is too weak, which is also why COLMAP split them.
- The gate held: nothing was forced in. Registering those frames into the main COLMAP model (for example with LingBot pose priors) would be a pipeline change, out of this experiment's scope.

### Second review fixes (`0649594`)

The final review of `44a781e..1014a44` found 0 Critical, 3 Important and 9 Minor. The Important ones are fixed with failing-first tests:
- **Wall faces:** each sample carries a view vector. Two surfaces count as the same only when seen from the same side, so both faces of a wall seen from two rooms are kept.
- **Order:** free-space votes now run before ownership. Ownership ranks only the samples free space kept, so a removed floater can no longer take the real surface with it.
- **Projection:** free-space projections round to pixel centres (they used to floor, a half-pixel bias).

| Run | Floaters median / p90 | Visible holes median / p90 | Stacking | Triangles | Top-down columns lost |
|---|---|---|---|---|---|
| lantai3 `phase3-006` | 2.8% / 9.9% | 0.5% / 3.7% | 0.37% | 6.64 M | 1.3% |
| lantai3 **`phase3-009`** | 2.5% / 10.2% | **0.4% / 3.4%** | 0.38% | 6.64 M | 1.1% |
| lantai2 `phase3-002` | 3.9% / 47.5% | — | 0.40% | 3.91 M | 0.2% |
| lantai2 **`phase3-004`** | 3.9% / 49.2% | — | 0.40% | 3.90 M | 0.2% |

- Every dropped sample keeps a replacement within reach (0 without).
- Tours: `lantai3-pt1-baseline2/phase3-009/tour-001.html` (87.0 MiB) and `lantai2-pt1-e2/phase3-004/tour-001.html` (63.6 MiB).

## Workspace cleanup — 2 December 2026

The user approved deleting old jobs and files, keeping only today's results and their inputs. The concrete list was confirmed before deletion.
- **Kept jobs:**
  - `lantai3-pt1-baseline2`, `lantai3-pt1-loop2` (v005 and the LingBot input), `lantai2-pt1` (S02 for e2), `lantai2-pt1-e2`;
  - `lantai3-videopanjang-v3` for Phase 4, with its reused `lantai3-videopanjang` job and `lantai3-videopanjang_E1_camera_A002` run;
  - the legacy `lantai2-pt1_E2_camera_A001` run.
- **Kept experiments:** `experiments/lingbot-scaffold` (except three failed attempts), LingBot `lingbot-pilot-loop2/infer-004` and `lingbot-pilot-lantai2-pt1/infer-003`.
- **Deleted:**
  - 8 old jobs and their `end_product` folders;
  - old legacy camera runs and logs, and the `loopcheck_smoke_*` runs;
  - the other LingBot pilot runs, maps and tours (paths mentioned in the pilot section below no longer exist);
  - `outputs/archive` (the 2026-10-16 cold archive);
  - server copies of the stationary, smoke, workshop and `lantai2_part4` videos;
  - matching `.run-index` entries.
- **Freed:** server 31.5 GiB (78.5 GiB free), laptop 4.9 GiB.
- **Verified:** all 186 runs and products referenced by the kept jobs resolve on the server.
- The server deletion list is kept in `outputs/.cleanup-2026-12-02.txt`.

## LingBot scaffold Phase 3: ownership fusion, bridge frames and the tour — 2 December 2026

**Question.** Does one owner per area give one world without stacked surfaces, at baseline2 detail, with a tour along the full LingBot path?

**Method.** Run on `lantai3-pt1-baseline2` with the Phase 2b poses (`phase2-005`). All outputs are under `outputs/experiments/lingbot-scaffold/lantai3-pt1-baseline2/`.
- **Ownership** (`ownership.py`):
  - grid cell = 2 × `sdf_trunc` (0.213);
  - the owner of a cell is the visit segment with the largest summed point quality: (DA3 conf / median) × the frame's gap-1 agreement × (median depth / depth);
  - another segment shares a cell only when its median point-to-plane distance to the owner's surface is ≤ gap-1 error × median depth (0.0071).
- **Bridge frames** (`scaffold_bridge_depth.py`, `bridge-003`):
  - the 20 LingBot-only frames are undistorted with the root OPENCV model and carried from the nearest placed frame (LingBot→root scale 3.011);
  - pose-conditioned DA3 runs in 5 windows padded with placed neighbours;
  - frame-to-model ICP is gated against the job's own frame-to-model overlap.
- **Fusion** (`scaffold_fuse.py`, `phase3-002`): GPU TSDF with the baseline2 `S06_surface_main` parameters (voxel 0.01329, `sdf_trunc` 0.1063).
  - `owned`: ownership masks plus accepted bridges in unowned cells;
  - `control`: S06 coverage masks only.
- **Stacking** (`surface_stacking.py`): the fraction of camera rays whose first front-facing hit has a second front-facing hit within the job's Phase 2 ICP reach behind it. The back sides of walls do not count.
- **Tour** (`scaffold_tour.py`): `export_room_tour` with the scaffold component (306 cameras, all LingBot frames) plus the components that failed placement. The viewer divisor adapts to the 100 MB budget.

**Ownership and bridges (first run, `phase3-002`).**
- 5.60 M samples fall into 19,305 cells.
- 5,072 (cell, segment) pairs are proven shared.
- Each segment loses 5–49% of its pixels to other owners.
- Bridges: 7 of 20 are accepted (fitness 0.40–0.70 against reference 0.73–0.99). The other 13 are rejected (0.0–0.67), including the three at 101 s that have no overlap at all. Rejected bridges keep their camera on the tour path.

**First run (`phase3-002`, cell ownership only).**
- Owned stacking was 1.58% against 1.44% for control, with the same number of stacked rays.
- The final review found the cause: cell ownership lets an offset layer through wherever it crosses into a cell its owner never sampled, roughly offset ÷ cell of the layer. That is 52–80% for offsets of 0.12–0.18.

**Review fix (`44a781e`), run `phase3-003`.**
- Each stride-4 sample is also masked when three conditions hold:
  - another segment's surface lies within the Phase 2 reach (0.184);
  - its point-to-plane distance exceeds the gap-1 tolerance (0.0071);
  - that segment's mean quality in its cell is higher.
- The decision applies per 4×4 pixel block.
- Bridges claim nothing, so they never cover an owned surface.
- The bridge gate's reference now uses unique frames (the root copy).
- 1.85 M of 5.60 M samples are in conflict. Masked pixels per segment: 8–90%.
- Bridges: 8/20 accepted.

**Comparison** (`phase3-003/compare-001.json`). Stacking limit: 0.184 (baseline2), 0.133 (loop2).

| Mesh | Worlds in tour | Triangles | Mean RGB | Stacking |
|---|---|---|---|---|
| Phase 3 `owned` (scaffold, `phase3-003`) | 3 (scaffold + 003 + 004) | 5.67 M | 0.594 / 0.575 / 0.538 | **0.45%** |
| Phase 3 `control` (no ownership) | — | 12.15 M | 0.602 / 0.588 / 0.555 | 1.44% |
| Phase 3 cell-only owned (`phase3-002`) | — | 9.83 M | 0.614 / 0.601 / 0.568 | 1.58% |
| baseline2 S06G architecture (main + 003 concatenated) | 5 | 12.66 M | 0.600 / 0.586 / 0.550 | 15.3% |
| baseline2 `main` alone | — | 10.11 M | 0.597 / 0.586 / 0.554 | 1.14% |
| loop2 v005 `main` (loop merge) | 1 | 12.88 M | 0.613 / 0.600 / 0.568 | 0.75% |

- **Completeness:** of the `phase3-002` surface, 97.2% still has a `phase3-003` surface within 0.184, and 99.98% within 0.4. The removed geometry is mostly duplicate and offset layers; the remaining holes are small (about 3% at 0.18–0.4).
- **Top-down map:** coverage 0.279, median grey 152. Rasters differ in extent between runs, so coverage is not comparable across runs.
- **Revisit and gap 1:** baseline2 after Phase 2b: 65.7% and 96.6%. loop2: 64.3% and 97.8%.
- **Tour:**
  - `phase3-003/tour-002.html` is 82.3 MiB (viewer divisor 757.7, adapted up from 630.6 at 62.5 MiB), with 1.37 M scaffold viewer triangles and 306 cameras;
  - `node --test web/tour/calibration.test.mjs`: 7/7.
- **Limits measured differently:** v005 is measured at limit 0.133; the others at 0.184.

**Gate reading.**
- **Passed:**
  - one world for the accepted components (279 placed cameras plus 27 path cameras);
  - owned stacking 0.45%: −69% against control, below v005 and baseline2 `main`, and 34× below the baseline2 one-world architecture;
  - colours and top-down map not dark;
  - HTML ≤ 100 MB.
- **Trade-off:** triangles 5.67 M against 12.9 M in baseline2 `main` + `001` + `002`. Duplicates are removed at the same voxel size (0.01329), and about 3% of the surface has small holes.
- **Next:** the user's visual review of `tour-002.html`.

### Phase 3c: holes found in the visual review, rank-order ownership

**Finding (user's visual review of `phase3-003/tour-002`).** There were many blocky holes. Only 0.44% of vertices are near black, so these are holes, not colour.

**Causes, measured on 5.6 M samples (36% masked).**
- **Inconsistent winner rules.** Cell ownership uses the summed quality; the per-point conflict uses the mean. Together they masked 17% of samples under both rules, and 9% of masked samples had no kept replacement within `sdf_trunc`.
- **No orientation check.** 42% of conflict-masked samples lay on surfaces more than 45° from the foreign plane (for example, a floor next to another segment's wall).
- **Area lost from the top:** 5.3% of 5 cm columns. At 2 voxels only 60% of the earlier surface was covered. The handoff check at 18 cm (97%) was too lenient to see it.

**Fix (`99dee6f`, `7ad6d07`).**
- Segments are ranked by median point quality. Going down the rank, a sample is dropped only when a better segment's *kept* sample lies within the Phase 2 reach on a surface of the same orientation (normals within 45°) and it sits further off that surface than `sdf_trunc`.
- Every dropped sample therefore has a replacement (measured: 0 without one). The cell rule is removed.
- Bridges come last and only fill where no kept surface is within reach.
- The tolerance is `sdf_trunc`, not the gap-1 tolerance. With 7 mm (`phase3-004`), every overlap turned into scattered 4×4 fragments, because DA3 disagrees by about 6 cm between visits. That run had stacking 2.08% against 1.44% for control, in every segment. Layers within the TSDF truncation are averaged into one surface anyway.

| Run | Ownership | Dropped samples | Stacking | Covered at 2 voxels | Top-down columns lost | Triangles |
|---|---|---|---|---|---|---|
| `phase3-003` | cells + per-point, 7 mm | 36% | 0.45% | 60%* | 5.3%* | 5.67 M |
| `phase3-004` | rank order, 7 mm | 30% | 2.08% | 89.6% | 0.5% | 12.37 M |
| `phase3-005` | rank order, `sdf_trunc` | 1.6% | 1.54% | 97.5% | 0.1% | 12.31 M |
| control | none | 0 | 1.44% | — | — | 12.15 M |

\* `phase3-003` is measured against `phase3-002`; the others against control.

**Tour.** `phase3-005/tour-001.html` is 90.3 MiB (divisor 630.6), with 2.11 M scaffold viewer triangles.

**Reading.**
- The trade-off is measured:
  - aggressive ownership (`phase3-003`) removes stacking but tears holes;
  - TSDF-consistent ownership (`phase3-005`) has no holes, and its stacking equals a plain one-world TSDF of the placed components.
- The plain one-world TSDF (control, 1.44%) is already 10× below the baseline2 concatenated architecture (15.3%). It is somewhat above baseline2 `main` alone (1.14%) and v005 (0.75%, measured at a smaller limit).
- The stacking metric counts only clean doubled layers. Noise the user perceives inside the TSDF truncation (wavy, averaged surfaces) is not measured. The visual review decides.

### Phase 3d: walkway floaters, global free-space votes

**Finding (user's visual review of `phase3-005/tour-001`).** No holes, but noise blocks the walkway at tour frames 1–36, 72–84, 156–186, 195–220 and 238–245 (0–17, 35–39, 69–84, 87–97 and 101–104 s).

**Measure.** Per camera, the fraction of observed pixels whose ray hits the mesh more than `sdf_trunc` before the camera's own depth (floaters). Hits land 0.24–0.46 m from the lens, where the camera itself sees 1.6–2.3 m.

| Seconds | Source | phase3-005 | baseline2 own component mesh |
|---|---|---|---|
| 0–17 | `component_001` | 86% | 6% |
| 35–38 | `component_002` | 100% | 4% |
| 69–84 | `main` | 83% | 84% |
| 87–97 | `main` | 85% | 85% |

Part of the noise is already in baseline2 `main`; the rest comes from merging components, visits and unfiltered bridge depth. The S06 contradiction filter only compares 8 nearest-in-time frames of one component.

**Fix (`4cf7de5`, `d4aca73`).**
- Every stride-4 sample is projected into every other placed and bridge frame:
  - a free vote when that frame sees a surface further than the sample by more than `sdf_trunc`;
  - a support vote when it sees the sample within `sdf_trunc`.
- Samples with more free than support votes are dropped (per 4×4 block), after ownership.

**Floaters versus visible holes** (median per camera; visible hole = the ray hits nothing where the camera saw a surface).

| Run | Free-space band | Floaters | Visible holes (median / p90) | Stacking | Triangles |
|---|---|---|---|---|---|
| `phase3-003` (holes in the user's review) | none | 30.6% | 7.7% / 24% | 0.45% | 5.67 M |
| `phase3-005` (walkway noise in the user's review) | none | 51% | 0.0% / 0.4% | 1.54% | 12.31 M |
| **`phase3-006`** | `sdf_trunc` | **2.8%** | **0.5% / 3.7%** | **0.37%** | 6.64 M |
| `phase3-007` | 3 × revisit error × depth | 23.6% | 0.2% / 1.5% | 0.77% | 10.11 M |

- **Walkway ranges in `phase3-006`:** 4.4%, 9%, 2.2% and 4.3% (were 86%, 100%, 83% and 85%).
- **Rays that pass the camera's own surface but hit a farther one:** 11.8%. That is inconsistent near geometry (moving people or objects, reflections) removed, with the surface behind still there.
- **Carving on the final mesh instead** (on `phase3-005`) gives the same trade-off.
- **Colours and map:** mean RGB 0.573 / 0.551 / 0.513; top-down coverage 0.325, median grey 155.
- **Tour:** `phase3-006/tour-001.html` is 87.0 MiB (divisor 757.7), with 1.59 M scaffold viewer triangles.

### Second video: `lantai2_B_part3` (`lantai2-pt1-e2`, 4 COLMAP components)

The existing job is reused (S02 from `lantai2-pt1`, its own E2 cameras, S05 at 504, `voxel_divisor` 80).

**LingBot V1 inference** (`lingbot-pilot-lantai2-pt1/infer-003`): crop + SDPA, keyframe interval 8, 381 frames in 112 s.
- `auto` picks FlashInfer, which runs out of memory allocating the paged cache for square crop frames (`infer-001`, `002`).
- Peak reserved was 15.03 GiB, above the script's `--budget-gib 14`, which `lingbot_pilot.py` does not enforce. The GPU was exclusive under the lock.

**Phase 2** (`phase2-001`).
- `main` (313 frames, RMS 1.23%), `component_001` (63, 3.04%) and `component_003` (13, 0.67%) are placed. `component_002` (26, 5.75%) is rejected. 389 of 415 frame rows are in one world.
- 21 segments; 5/6 junctions and 2/10 loops kept. The graph without loops was chosen.

| Measure | Before | After |
|---|---|---|
| Revisit within 5% | 56.0% | **75.6%** |
| Junction within 5% | 48.9% | 73.1% |
| Gap 1 | 96.4% | 96.4% |

**Phase 3** (`phase3-001`).
- The bridge DA3 run stopped at the resource guard: server disk had 46.9 GiB free against the required 50 GiB. Fusion ran without bridges.
- Ownership kept 99.3% of samples; free space dropped 13.2%.

| Mesh | Worlds in tour | Triangles | Mean RGB | Stacking | Floaters median / p90 |
|---|---|---|---|---|---|
| scaffold (owned) | 2 (scaffold + `component_002`) | 3.90 M | 0.469 / 0.460 / 0.420 | 0.43% | 3.9% / 47.5% |
| control | — | 4.86 M | 0.469 / 0.463 / 0.425 | 0.48% | 15.7% / 71% |
| delivered `lantai2-pt1-e2` tour | 4 separate | main 3.71 M | 0.474 / 0.462 / 0.421 | main 0.37% | — |
| delivered S06G architecture | — | 5.61 M | — | **14.6%** | — |

- **Holes:** covered at 2 voxels 83.7%, top-down columns lost 0.2%.
- **Top-down map:** coverage 0.293, median grey 131. The video is darker than lantai3.
- **Tour:** `phase3-001/tour-001.html` is 50.1 MiB (divisor 630), with 381 path cameras.
- **Rerun with bridges after the cleanup** (`bridge-002`, `phase3-002`):
  - 6 LingBot-only frames got DA3 depth and 2 passed the gate (the other 6 path frames belong to the rejected `component_002`);
  - the mesh barely changes: 3.91 M triangles, stacking 0.40%, floaters 3.9% / 47.5%;
  - `phase3-002/tour-001.html` is 50.1 MiB;
  - `bridge-001` is the attempt stopped by the disk guard.

## LingBot scaffold Phase 2: placement and segment refinement — 2 December 2026

**Question.** Can the LingBot V1 trajectory place every COLMAP component in one world, and can GPU ICP between visit segments plus a pose graph remove the pose offsets at revisits?

**Method.** `scripts/scaffold_place_refine.py` reads the job's S05 depth runs and the pilot predictions (`lingbot-pilot-loop2/infer-004`). It writes `outputs/experiments/lingbot-scaffold/JOB/phase2-NNN/{report.json,poses.npz}`.
- **Placement:** trimmed Sim3 of each component onto the LingBot centres. A component is accepted when its RMS is at most 3× the root's RMS.
- **Segments:** a segment breaks on a component change or after 2× the median depth of path.
- **Edges:** odometry edges come from ICP between consecutive segments of one component. Loop edges come from segment pairs that share a revisit.
- **Pose graph:** Open3D LM, with node 0 = the root's first segment.
- **Placement fix (`3b4bd37`):** camera walks on one floor are near-planar (third singular value 0.5–1% of the first). The unconstrained Umeyama optimum on baseline2 `main` was a reflection: proper rotation RMS 1.83%, mirror RMS 1.83%. The scaffold now takes the best proper rotation (`fit_similarity(proper_inputs=True)`). `model_merge` keeps the strict guard.

**Placement (`lantai3-pt1-baseline2`, phase2-001).**

| Component | Frames | RMS / extent | Result |
|---|---|---|---|
| `main` (root) | 211 | 1.44% | accepted |
| `component_001` | 61 | 1.48% | accepted |
| `component_002` | 27 | 1.55% | accepted |
| `component_003` | 24 | 5.00% | rejected (residual) |
| `component_004` | 3 | 4.92% | rejected (residual) |

299 of 326 frames are in one world.

**Refinement.**

| Job | Segments | Odometry / loop candidates / kept | Correction shift median / max | Gap 1 within 5% | Gap 10 | Revisit within 5% | Cross-component revisit |
|---|---|---|---|---|---|---|---|
| `lantai3-pt1-loop2`, before | 11 | — | — | 97.8% | 72.6% | 64.3% (12 pairs) | none |
| `lantai3-pt1-loop2`, after (phase2-002) | 11 | 10 / 2 / 2 | 9.3 cm / 19.0 cm | 97.8% | 72.8% | 60.1% | none |
| `lantai3-pt1-baseline2`, before = after (phase2-001) | 50 | 9 / 3 / 3 | 0 / 0 (graph not connected) | 96.6% | 82.1% | 65.7% (12 pairs) | 0 pairs |

**Diagnosis (per-edge ICP).**
- **Odometry ICP adds noise.** Consecutive segments of loop2 `main` already agree (gap 1 97.8%). Yet ICP moved them by 4–18 cm and 0.3–2.3°, with fitness 0.34–0.84. The inlier RMSE (3.2–4.1 cm) is about a quarter of the 13 cm correspondence distance, so DA3 noise sets the ICP equilibrium. The pose graph spreads that noise, and revisit agreement drops 4 points.
- **Baseline2 components interleave.** `component_001` and `component_002` take alternate frames over the same stretch of video, so 38 one-frame segments alternate labels. Odometry needs the same label, so there are no edges between them and the graph is disconnected. All 12 revisit pairs lie inside `main`; the revisit finder (path ≥ 2× depth) never pairs frames that are close in time across components.

**Gate: not passed.**
- Placement: passed (one world, 92% of frames).
- Loop edges: none cross-component.
- Pose graph: odometry ICP noise lowers revisit agreement (64.3% → 60.1%).
- Gap 1: did not drop.

### Phase 2b: COLMAP odometry, component junctions, gated loops

**Changes (`23ce224`, `c9ccf41`, `e841cb6`).**
- **Odometry:** successive segments of one component keep their COLMAP relative pose (identity edges, measured at identity).
- **Segments:** one segment per component per path window, so interleaved components no longer split into one-frame segments.
- **Junction edges:** ICP between segments of different components that are adjacent in time. The reach is 3 × the median junction depth error × the median depth (57 cm on baseline2). The revisit reach (18 cm) found no correspondences there.
- **Edge gate:** an ICP edge is kept when it overlaps as well as the job's odometry and raises the depth agreement of its own frame pairs.
- **Loops:** used only when the optimised graph with them beats the graph without them on revisit agreement.
- **Groups:** each connected group of segments is optimised with its lowest node fixed.

**Oracle check (in-sample, optimistic).** For each revisit pair, ICP applied directly between the two frames:
- loop2: mean agreement 61.1% → 65.9%;
- baseline2: 64.4% → 69.1%;
- segment-level ICP: 60.6% and 60.8%.

Against the 97% gap-1 reference, a rigid pose correction can close at most about 5 points. The rest of the revisit disagreement is view-dependent DA3 depth, which is not rigid. Ownership fusion (Phase 3, one owner per area) is the designed answer to that.

**Review fixes (`869eded`).**
- Odometry edges without overlap get the median information of the overlapping ones, and stay out of the gate reference.
- Every ICP edge is scored (fitness, RMSE, information) at the revisit reach, so junctions are compared like for like with odometry.
- Agreement gates also require that a move keeps at least half of the overlapping pixels.

**Results.** "Junction" means adjacent frames from different components. The junction figures are **in-sample and optimistic**: the same pairs set the junction reach and decided which junction edges to keep.

| Job | Graph | Junction within 5% (median error) | Revisit within 5% | Gap 1 | Gap 10 |
|---|---|---|---|---|---|
| `lantai3-pt1-baseline2`, before | — | 27.7% (11.2%) | 65.7% | 96.6% | 82.1% |
| `lantai3-pt1-baseline2`, after (phase2-005) | 12 odometry, 4/5 junctions, 0/3 loops | **77.6% (3.0%)**, in-sample | 65.7% | 96.6% | 83.7% |
| `lantai3-pt1-loop2`, before = after (phase2-006) | 11 odometry, loops rejected by the graph gate | — | 64.3% | 97.8% | 72.6% |

- **Junctions:** the `component_001` ↔ `component_002` junctions align. The `component_002` ↔ `main` junction has no overlap even at 57 cm (fitness 0.01), so that group keeps its LingBot placement relative to `main`.

**Gate reading.**
- Placement: passed (299/326 frames in one world).
- Junctions: 27.7% → 77.6% (in-sample).
- Gap 1: did not drop.
- Revisit agreement: not raised. The cause is non-rigid depth, not pose, and pose refinement cannot fix it.

## LingBot scaffold Phase 1: depth scale on revisits — 2 December 2026

**Question.** Does a per-frame DA3 depth scale correction remove the stacking at revisited places inside one COLMAP world? Phase 1 is the gate before LingBot placement and dense refinement.

**Method.** `scripts/scaffold_scale_experiment.py` reads an existing S05 depth run and writes `outputs/experiments/lingbot-scaffold/JOB/phase1-003/report.json`. Poses stay unchanged.
- **Revisit pairs** are found automatically (`find_revisits`). All thresholds come from the frames: centre distance ≤ median depth, path ≥ 2× median depth, axes within the horizontal FOV. Each pair is unique per source and per target frame.
- **The scale solve** (`normalise_scales`) gives one log-scale per frame. It uses neighbour pairs (i+1, i+2) plus revisit pairs, two passes, and 3 × 1.4826 × MAD rejection computed per constraint kind.
- **Overlap minimum:** half the median overlap of each pair class.
- **Caveat:** "after" is measured on the same revisit pairs that fed the solve, so it is an optimistic, in-sample figure.

| Job (`S05_depth_main`) | Frames | Revisit pairs (used) | Revisit within 5% | Revisit median error | Gap 1 within 5% | Gap 10 within 5% | Scale p10–p90 |
|---|---|---|---|---|---|---|---|
| `lantai3-pt1-loop2`, before | 273 | 12 (10) | 64.3% | 2.6% | 97.8% | 72.6% | — |
| `lantai3-pt1-loop2`, after | | 1 rejected | 67.6% | 2.5% | 97.9% | 79.9% | 0.926–1.052 |
| `lantai3-pt1-baseline2`, before | 211 | 12 (10) | 65.7% | 3.6% | 97.8% | 80.2% | — |
| `lantai3-pt1-baseline2`, after | | 0 rejected | 66.7% | 3.4% | 97.7% | 82.6% | 0.973–1.020 |

**Findings.**
- **Revisits disagree even inside one COLMAP world.** Baseline2 `main` revisits agree only 66%, while consecutive frames agree 98%.
- **The scale correction is small at revisits:** +3 points on loop2, +1 on baseline2.
  - Gap 10 improves by 2–7 points, and gap 1 is unchanged.
  - The revisit residual spread after the solve (MAD 0.4–0.9%) is far below the 3% revisit error. The disagreement is therefore not a uniform depth scale; it is spatial, which points to pose.
- **Earlier runs were superseded.**
  - phase1-001 dropped every revisit constraint, because the overlap minimum came from neighbours.
  - phase1-002 still rejected genuine revisits with one MAD over all constraints, and let one standing spot feed many pairs.
  - The final review found these problems, and both are fixed with tests.

**Gate reading.** Depth scale is not the main cause. The revisit disagreement must be removed by pose refinement: Phase 2, multi-frame dense alignment between visit segments.

## GPU surface quality on `lantai3-pt1-loop2` — 1 December 2026

- **v003, the 504 defaults on the GPU path.**
  - S05: 91 s, 6.2 GiB.
  - S06 (GPU evidence + TSDF): 174 s, 2.4 GiB GPU. The adaptive tolerance has a median of 3.5% and a p90 of 9.3%, against the fixed 12% before.
  - Pixels rejected as contradictions: 1.08 M, up from 0.43 M.
  - Coverage mesh: 5.39 M triangles, down from 5.62 M.
- **Measurements.** Experiment stages `X05_*` and `X06_*` ran through StageRunner, with the GPU lock and guards, on the same cameras.

  | Run | Result |
  |---|---|
  | DA3 504 | gap 1: 0.57% / 97%; gap 10: 3.9% / 60%; 6.2 GiB |
  | DA3 756 | gap 1: 0.45% / 98%; gap 10: 2.2% / 85%; 11.6 GiB; 96 s |
  | TSDF /80 on 756 depth | 4.34 M triangles; 2.8 GiB GPU; 3.9 GiB RSS |
  | TSDF /120 | 11.8 M triangles; 6.0 GiB GPU; 5.4 GiB RSS |
  | TSDF /160 | Open3D CUDA "illegal memory access" during integration |

  - Divisor /120 first exceeded the 6 GiB host budget in the mesh export. Open3D's topology statistics were the cause, so they were replaced by NumPy/SciPy statistics with matching results.
- **v004.**
  - Settings: `loop2` job processing changed to 756 / 120 / 8 neighbours / viewer divisor 650. The previous values are kept in `processing_history`.
  - S05: 139 s, 11.6 GiB.
  - S06: 190 s, 11.8 M triangles.
  - Viewer mesh: 4.0 M triangles.
  - Sizes: HTML 108.5 MB, up from 43.9 MB in v003; `mesh/main.glb` 241 MB.
  - The user's visual review is pending.
- **A rerun found that the loop-check decision was bound to the pairs run ID.** S03L had rerun after shared-module edits and produced byte-identical evidence, so the binding is now the evidence SHA.

## LingBot-Map V1 pilot on `lantai3-pt1-loop2` — 1 December 2026

- **What ran.**
  - Model: `robbyant/lingbot-map` `lingbot-map-long.pt`, Apache 2.0, revision `e8984048`, 4,632,303,465 B.
  - Environment: new server `.venv-lingbot` (Python 3.11, torch 2.8.0+cu128) with `vendor/lingbot-map` at `0d9b790b`.
  - Script: `scripts/lingbot_pilot.py`. This is an experiment, not a pipeline stage. Jobs and deliveries were not touched.
- **Input.** The same 306 S02 keyframes as the baseline. The upstream `crop` preprocessing gives 518×518, so part of each frame's field of view is cropped.
- **Memory.**
  - SDPA attention ran out of memory on the 16 GB RTX 5080 at keyframe interval 1, 2 and 4.
  - Interval 8 fit: peak 12.99 GiB reserved, within the 14 GiB budget, 54.9 s inference.
  - Every frame still gets a pose and depth; only every 8th frame enters the KV memory. FlashInfer (paged KV) is untried.
- **Output.**
  - One continuous trajectory for all 306 frames. COLMAP registered 265/306.
  - The point head is absent, so world points were unprojected from depth, intrinsics and pose. 16.4 M of 20.5 M points have `depth_conf > 1.5`.
  - Arbitrary scale. Up comes from the mean camera axis. The cut uses the S07 rule.
- **Maps for review.** `outputs/experiments/lingbot-pilot-loop2/map-004/lingbot-topdown.png` (and `-path.png` with the camera path), compared against `end_product/lantai3-pt1-loop2/v002/denah/main-topdown.png`. Server-side predictions are kept in `outputs/experiments/lingbot-pilot-loop2/infer-004/`. Attempts 001–003 failed before saving; their folders hold no results.
- The user judged the LingBot map clean.
- Point tour for a 3D check: `outputs/experiments/lingbot-pilot-loop2/tour-005.html` (66 MiB, offline). It holds 3,000,000 voxel-sampled points (one per 1/1500 of the scene span), 306 cameras, the camera path and the Peta warna map. The viewer now draws glTF POINTS primitives as 2-pixel dots. These are points, not a TSDF mesh.
- The user found the point tour still dotty. The second run fixed both pilot weaknesses and fused a mesh:
  - **`infer-006`: whole frames.** Portrait 1080×1920 frames are rotated 90° for LingBot (upstream `rotate_clockwise_90`) and rotated back afterwards, so nothing is cropped. Processed size is 518×294.
  - **FlashInfer.** The server's CUDA 12.8 toolkit was used through `CUDA_HOME`, without changing the system. Keyframe interval 1 then fits: every frame enters the model memory, peak 12.64 GiB reserved, 54.6 s.
  - **`fuse-006`: TSDF fusion with the baseline S06 code.** It uses `spatial_masks` (confidence quantile 0.02, edge 0.08, no people masks), `scene_parameters` (median depth / 100 voxel, 8-voxel truncation) and `integrate_mesh`. Result: 16.57 M triangles in the full mesh, and 1.54 M triangles in the viewer mesh (S07 clustering at 1/450 of the extent).
- Mesh tour: `outputs/experiments/lingbot-pilot-loop2/tour-006.html` (40.6 MiB). It holds 306 cameras and the Peta warna map from the mesh, and loads without console errors. Review is pending with the user.
- **Review of tour-006: the user found the mesh broken and very unclear.**
- **Numeric analysis.** No interior imagery was viewed. Method: reproject each frame's confident depth into the frame k keyframes later and compare with that frame's depth. The table shows the median absolute relative error and the share of points within 5%.

  | Run | Input | KV interval | gap 1 | gap 3 | gap 10 |
  |---|---|---|---|---|---|
  | Baseline DA3 + COLMAP (265 frames) | 504×280 | — | 0.6% / 97% | 1.2% / 91% | 3.9% / 60% |
  | 004 LingBot | crop 518×518 (top/bottom lost) | 8 | 2.0% / 81% | 2.7% / 72% | 4.6% / 53% |
  | 010 LingBot | upright whole frame 294×518 | 1 | 2.9% / 69% | 6.0% / 45% | 11.1% / 24% |
  | 006 / 008 LingBot | rotated 90° (FlashInfer / SDPA) | 1 | 5.8% / 43% | 10.2% / 25% | 17.6% / 13% |
  | 009 LingBot | rotated 90° | 8 | 10.2% / 25% | 16.9% / 15% | 22.1% / 12% |

- **Findings.**
  - Rotated input caused the broken mesh: depth is 3–5× less consistent than with upright crop input. FlashInfer had no effect (006 equals 008).
  - Edge alignment between depth and image is normal in every run, so the rotate-back code is correct.
  - Even the best LingBot depth is about 3.5× less consistent between neighbouring frames than the pose-conditioned DA3 depth. TSDF needs that local consistency.
  - LingBot's strength is one continuous trajectory over all 306 frames. Its clean top-down look comes from the 2D projection hiding local depth errors.
- **Other runs.**
  - 007 (crop with FlashInfer) ran out of memory while allocating the paged cache for square frames.
  - The `fuse-004` mesh tour is `outputs/experiments/lingbot-pilot-loop2/tour-004-mesh.html`.
  - The preprocessing default stays `crop`.

## Top-down colour map on `lantai3-pt1-loop2` — 1 December 2026

- `repackage --job-id lantai3-pt1-loop2 --rebuild` restarted the finished server worker. S02, S03, S03_continuity, S03L, S05 depth, S06 and S06R were reused; only S06G_global and S07_tour ran again (CPU, no GPU).
- New delivery `end_product/lantai3-pt1-loop2/v002`; v001 is unchanged. `denah/main-topdown.png` is 2.26 MB beside `main.png` (0.23 MB) and `main.svg`. The job has one component, so there is no separate `architecture` map.
- Visual review of the map is pending with the user; the map is not accepted quality evidence.

## Pembersihan workspace — 25 November 2026

Atas persetujuan pengguna, folder job, produk `end_product` dan run eksperimen lepas berikut dihapus dari lokal dan server: 16 job lama Oktober (lantai2_part4, lantai3_adaptive, aligned, dense, global, part1, part2_1023, longseq_baseline, stationary-test, workshop_1028), `lantai3-videopanjang-v2`, E1 `A001`, E2 `A001`, serta run `*_l3p2_*`, `bench_*` dan `*_glass*`. Yang disimpan: `lantai3-videopanjang`, `lantai3-videopanjang-v3`, `workshop-lantai3-pt1`, E1 `A002`, `outputs/archive`, `end_product/part1`, `part2` dan cache layout. Bagian riwayat di bawah tetap menjadi catatan, tetapi file bukti run yang dihapus tidak tersedia lagi.

## Adaptive merge gate on saved models — 30 November 2026

**Why.** The user reported that the `lantai3-pt1-loop` tour was connected but noisy, noisier than `lantai3-pt1-e3`. Its continuity merge had been rejected (`sim3_failed`), so S06G stacked two TSDF meshes. The user asked for a gate that works for every environment, without hardcoded thresholds.

**Change** (branch `feat/adaptive-merge`): point correspondences from shared keypoints, an LMedS seed with MAD refit, and a held-out reprojection gate relative to the target's own error. The error-growth limit is now mean + std of the merged inputs. Overlapping unmerged continuity areas fall back to the baseline.

**Read-only CPU check** of the gate on the saved mapping models on the server (no merge, no new attempt):

| Run | Models (images) | Shared frames | Correspondences fit / held out / inliers | Median aligned / p95 own px | Gate |
|---|---|---|---|---|---|
| `lantai3-pt1-loop` `S03_continuity_A001` | 209 + 78 | 20 | 1956 / 977 / 1403 | 0.78 / 2.35 | accept (was `sim3_failed`) |
| `lantai3-pt1_E3_camera_A001` | 206 + 79 | 20 | 2072 / 1035 / 1462 | 0.74 / 2.28 | accept (as before) |
| `workshop-e3_E3_camera_A001` | 1 model | — | — | — | no merge needed |

- Per shared frame in `lantai3-pt1-loop`: 19 of the 20 frames agree to 0.01–0.02 median camera steps and ≤ 0.05°. The 20th, `keyframe_000050`, is registered in the large model with a single 3D point, so its pose is unreliable: 10,245 steps and 94.6° off. That one frame broke the old centre-only fit, and it also dominates the reported `center_max_relative` / `orientation_max_degrees` diagnostics. The point gate is unaffected, because the frame contributes at most one correspondence.
- The re-triangulation, global BA and error-growth check run only in a new `S03_continuity` attempt. That needs a new job; depth then needs GPU confirmation.

**Full job `lantai3-pt1-loop2`** — 1 December 2026, same video and settings as `lantai3-pt1-loop`, branch code. The user confirmed GPU 1.

- `S03_continuity_A001` (CPU, about 1 min after the baseline S03) merged both models into one:
  - 2857 correspondences: 1905 fit / 952 held out / 1378 inliers.
  - Median aligned error 0.74 px vs p95 own 2.39 px. Scale 0.587.
  - After re-triangulation and global BA: mean observation error 0.95 px vs a limit of 1.66 px (inputs 0.92 ± 0.73 and 0.94 ± 0.73 px).
  - 265 registered images, 21,808 points.
- The loop check was approved in the dashboard.
- The first depth attempt failed at once with `Model config missing or unexpectedly large`. The server Hugging Face cache had been cleared during a disk cleanup. DA3-LARGE was re-downloaded at the pinned revision, with byte size and SHA-256 matching the LFS id, and depth `A002` passed on GPU 1.
- **Result:**
  - One component (`main`). S06G reports `no_alignment` because there is nothing to join, the same as `lantai3-pt1-e3`; `lantai3-pt1-loop` had two components and `aligned_partial`.
  - Coverage is 265/306 frames, equal to E3. `lantai3-pt1-loop` had 267.
  - Delivery is `end_product/lantai3-pt1-loop2/v001`. Visual review (noise against `lantai3-pt1-loop` and E3) is pending with the user.

## First UI job with the automatic loop check — 30 November 2026

**Job `lantai3-pt1-loop`** was started by the user from the dashboard on `raw_videos/lantai3_part1.MOV`, with `processing.continuity.enabled: true`.

- The baseline S03 gave 4 accepted areas, 280 frames, so `S03_continuity` ran on CPU: seeded E3 flags, about 4 min.
- The merge did not happen. The 20 shared frames were kept separate with `sim3_failed`: "Camera centers are collinear or too poorly conditioned". The continuity run has 2 areas: 209 + 78 frames, 267 in total.
- `S03L_loop_pairs` found 8 pairs, 0:07–0:30 ↔ 1:49–1:50, with 9–29 shared points, 13–44° and 21–29 median steps.
- The worker stopped at `awaiting_loop_check`. GPU 1 stayed idle (2 MiB).
- **Bug found in this run and fixed (`999fc10`).** The area count used `select_components(job_dir=None)`, which drops a component whose trajectory has extreme outliers. The first card therefore showed 78 frames / 1 area. `accepted_areas()` now drops the outlier frames instead. After a CPU-only resume, the card showed baseline 280 frames / 4 areas → 267 / 2, lost 0:05, 0:35–0:37 and 1:43–1:44. The continuity run was reused from cache; only the pairs run re-ran (`A002`).
- The user approved in the dashboard. The decision file was bound to `A002` and its SHA, and the server state became `decided / approved`. Depth ran on GPU 1 only.
- **Result:**
  - S06G `aligned_partial` joined both areas, so the tour has one `architecture` world: 267 cameras over 6.5–131.0 s.
  - Browser QA passed: offline, 1 component.
  - Delivery is `end_product/lantai3-pt1-loop/v001`. Review is pending.
  - The S06G mesh is a concatenation of two TSDFs, so duplicate surfaces like those in `lantai3-pt1-e2` may appear.

## Workshop: UI baseline and E3 camera run — 26 November 2026

**Job `workshop-e3`** was started by the user from the UI. It is a baseline run: sequential matching with overlap 32, no loop detection, no merge. The recording is a 69 s loop around one workshop room, sampled at 167 frames.

The tour has 3 worlds:

| World | Span | Cameras |
|---|---|---:|
| Combined architecture (`main` + `component_001`, 20 shared frames) | 7.2–69.0 s | 134 |
| `component_002` | 0.1–7.2 s | 15 |
| `component_003` | 47.1–47.8 s | 3 |

The causes:

- **0–7 s** shares only frame 7.19 with `main`. Frames 6.05 and 6.52 match 7.19 with 79–112 inliers, but have 0 inliers with 7.87 s onward, because the camera turns quickly. S06G needs 6 shared frames.
- **47.5–54.1 s** (16 frames) do not register, despite 1,300–2,200 keypoints and up to 400 inliers between neighbours.
  - The camera barely moves here (motion 0.009–0.03), so there is little parallax.
  - Intrinsics are unrefined, so every pair is verified as `UNCALIBRATED` and pure rotation cannot be told apart.

**E3 `workshop-e3_E3_camera_A001`** runs on CPU in one attempt. It uses the seed features only, sequential overlap 32, quadratic overlap and loop detection, intrinsics frozen from `component_000`, `min_model_size=10` and `--merge-shared-models`.

- Mapping alone returns a single model, so no merge is needed. It holds 160 of 167 frames over 0.1–50.8 and 55.0–69.0 s, with median 0.68 px and p95 2.38 px.
- Only 51.5–54.1 s stays unregistered.
- The seed database SHA is unchanged.
- The long-range links are strong: 74–254 shared 3D points per image pair. For example, 0:05–0:06 ↔ 0:30 has view angles of 10–16° and a centre distance of about 2 median steps.
- The user checked 8 loop pairs by eye. All show the same place.
  - Pairs 4–6 show a person present in one frame and gone in the other.
  - In pair 7 the two viewpoints are far apart but face the same left corner.

**Job `workshop-e3-merge`** (27 November 2026) reuses audit `workshop-e3_1a7a31b7_S02_audit_693463aa_A001` and camera `workshop-e3_E3_camera_A001`, then runs DA3 depth on GPU 1, TSDF, tour and packaging. The input is `raw_videos/workshop.MOV`, which has the same SHA-256 as the UI upload; the UI upload path does not exist locally, so the first launch stopped with `Input video missing` before any processing.

- S06G reports one component (`main`), 0 edges and no fallback components: the tour has a single world.
- Browser QA passed: offline, 1 component, no mobile overflow.
- Delivery is `end_product/workshop-e3-merge/v001`; review is pending.
- People who walk through the frames at 0:24–0:46 may leave ghost surfaces in the TSDF.
- User check of the tour: the room is connected as one, it is tidier than `workshop-e3`, and no ghost surfaces from the people are visible.

## E3: merged camera models on `lantai3-pt1` and `lantai2-pt1` — 26 November 2026

**Why.** The `lantai3-pt1-e2` tour looked noisy. S06G concatenates the component meshes without duplicate removal, and these components overlap heavily:

| Measure | `lantai3-pt1-e2` | `lantai2-pt1-e2` |
|---|---:|---:|
| Share of `main` overlapping `component_001` | 82% | 27% |
| Overlap that is offset rather than coincident | 76% | — |
| Median offset, as % of the diagonal | 1.18 | 0.40 |

The camera fit on the shared frames is near exact (centre residual about 0.03%), so the offset comes from separate per-component depth and TSDF.

**E3** (`--merge-shared-models`) is seeded from the E2 database, which holds the loop matches the user checked. It re-verifies with intrinsics frozen from `component_000`, maps with `min_model_size=10`, then merges models that share at least 6 registered frames:

- Sim(3) fitted on the shared camera centres.
- Re-triangulation from the database.
- One global bundle adjustment.

The seed database SHAs are unchanged.

| Run | Models from mapping | Merge | Result | Median / p95 px |
|---|---|---|---|---|
| `lantai3-pt1_E3_camera_A001` | 2 (20 shared frames) | merged: scale 0.597, centre residual 5.8e-5 relative, error 0.88 / 0.91 → 0.94 px, 21,963 points | 1 component, 265 frames, 6.5–131.0 s | 0.73 / 2.58 |
| `lantai2-pt1_E3_camera_A001` | 1 large model (362 frames) plus 1 rejected 2-frame model | not needed | 1 component, 6.9–148.1 s | 0.76 / 2.54 |

- In `lantai3-pt1`, the frames at 34.99–36.76 s are no longer registered compared with E2. This is around the old overexposed 37 s split.
- Both camera runs predate the gate fix (`4d98563`). On 27 November 2026 the fixed gate was re-evaluated on the saved `lantai3-pt1` mapping models `sparse/0` and `sparse/1`, on CPU and read-only. It accepts them: centre max 2.7e-4 relative and orientation max 0.08°, against limits of 0.02 and 3°. The merged error of 0.94 px is within 1.5 × 0.91 px. `lantai2-pt1` had no merge. Neither result changes, so no rerun is needed.

**Jobs `lantai3-pt1-e3` and `lantai2-pt1-e3`** reuse their baseline audits and the E3 cameras. DA3 depth ran on the authorized GPU only, one job after the other.

- Each tour has one `main` world: 265 cameras over 6.5–131.0 s, and 362 cameras over 6.9–148.1 s.
- S06G reports `no_alignment` because there is a single component, so nothing is concatenated.
- Browser QA passed, offline, with 1 component each.
- The deliveries are `end_product/lantai3-pt1-e3/v001` and `end_product/lantai2-pt1-e3/v001`. Review is pending and quality is unassessed.
- User visual check:
  - `lantai2-pt1-e3` is tidy and smooth. The user notes the room is simpler and the recording steadier.
  - `lantai3-pt1-e3` is better than E2, but some point-cloud noise remains.
  - Overall: an improvement, not fully clean.

## Baseline and E2 on `lantai3-pt1` — 26 November 2026

This is a second test of the E2 workflow, on `raw_videos/lantai3_part1.MOV` (131 s). The user notes that the recording does not end where it started.

**Baseline job `lantai3-pt1`.** Matching is sequential with overlap 32 and no loop detection. The delivery is `end_product/lantai3-pt1/v001` and browser QA passed.

- The tour has 2 worlds:
  - `architecture`, 5.4–36.8 s, built from `component_001` and `component_002` (20 shared frames).
  - `main`, 38.5–131.0 s.
- At 36.8–38.1 s:
  - Keypoints drop to 260–400, against 900–1,600 normally.
  - The image brightens and is partly overexposed.
  - Two frames are blurred.
  - Five frames do not register, and no pair crossing 37 s has inliers.
- The 0–4.7 s frames match each other but do not register.

**E2 `lantai3-pt1_E2_camera_A001`** uses the same flags as for `lantai2-pt1`.

- The 37 s split remains.
- Loop detection links 0:07–0:30 with 1:49–1:50:
  - 9–29 shared 3D points per pair.
  - View angles of 16–44°.
  - Centre distances of 5.2–7.1 units, in a model about 10.5 units across.
- The 108.5–117.9 s frames register in both `component_000` and `component_001` (20 shared frames).
- The user checked six pairs by eye. At 1:49 the camera is at a different position but looks in almost the same direction.

**Job `lantai3-pt1-e2`** reuses the baseline audit and the E2 cameras. DA3 depth ran on the authorized GPU only.

- S06G aligns `main`, `component_001` and `component_002`, leaving no fallback world.
- The tour has one architecture world: 274 cameras covering 6.5–131.0 s.
- The delivery is `end_product/lantai3-pt1-e2/v001`. Browser QA passed, offline, with 1 component. Review is pending and quality is unassessed.

## E1/E2 cameras on `lantai2-pt1` — 25 November 2026

The baseline S03 for `lantai2-pt1` (sequential matching, overlap 32, no loop detection) has two accepted worlds that split at 55–56 s.

- At 53–56 s the camera turns in a room corner close to the wall, with little texture (181–346 keypoints against 1,100–1,700 normally) and little parallax.
- Frame 55.97 s does not register.
- 55.10 s has no inliers with the following world.
- The 0–6 s frames are sharp but nearly stationary. The 149–151 s frames are blurred and dark.

Both attempts are seeded from the baseline database on 4 CPU threads, with intrinsics frozen from `component_000` and `min_model_size=10`. E2 also uses quadratic overlap and loop detection.

| Run | Accepted worlds, in seconds | Frames registered |
|---|---|---:|
| Baseline | 56.5–148.1, 6.9–55.1, 61.2–61.9 | 362 / 381 |
| E1 `lantai2-pt1_E1_camera_A001` | 56.5–148.8, 6.9–55.1 | 363 / 381 |
| E2 `lantai2-pt1_E2_camera_A001` | 6.9–126.6, 119.4–148.1, 131.5–143.0, 0.0–6.1 | 375 / 381 |

- E1 does not close the 55–56 s split.
- E2 joins 6.9–55.1 with 56.5–126.6 through a loop link, not across 55–56 s.
  - The strongest links are 0:15–0:25 ↔ 1:50 (up to 72 shared 3D points per image pair, 239 shared points in total).
  - E2 also splits the 126–148 s end into two worlds.
- The user checked six loop pairs (0:08–0:21 ↔ 1:45–1:51) by eye. Each pair views the same direction from a different position.
- The E2 poses agree with that check: view angles of 8–28° (58° for one pair) and centre distances of 1.6–4.6 units, in a model about 12 units across.

Job `lantai2-pt1-e2` reuses the baseline audit and the E2 cameras via `--reuse-config`. DA3 depth ran on the authorized GPU only, and the worker took about 6 minutes.

- S06G status is `aligned_partial`. `main`, `component_001` and `component_002` are aligned into one architecture world with 362 cameras covering 6.9–148.1 s.
- `component_003` (0.0–6.1 s, 13 frames) stays a separate fallback world.
- `component_004` (2 frames) is rejected by camera quality.
- The delivery is `end_product/lantai2-pt1-e2/v001`. Browser QA passed, offline, with 2 components. Review is pending and quality is unassessed.
- The earlier job `lantai2-pt1` and its delivery are unchanged.
- The user checked the tour by eye. The result is better than the baseline, and the combined architecture world is connected almost completely.

## v3: depth and tour from E1 cameras on `lantai3-videopanjang` — 25 November 2026

Job `lantai3-videopanjang-v3` reuses the v1 audit (`…S02_audit_693463aa_A004`) and the E1 cameras (`lantai3-videopanjang_E1_camera_A002`) via `--reuse-config`. DA3 depth ran on the authorized GPU only.

| Diagnostic | v2 | v3 (E1) |
|---|---:|---:|
| Components in tour | 20 | 10 |
| Processed frames | 525 / 654 | 460 / 654 |
| Failed components | 1 | 0 |
| S06G status | `aligned_partial` (2 aligned) | `no_alignment` (root `main` only) |

- E1 components do not share the 6 frames that S06G needs per edge, so every component except `main` stays a separate fallback world.
- The delivery is `end_product/lantai3-videopanjang-v3/v001`. Review is pending and quality is unassessed.
- Delivery `v002` repackages the same products with the recording-timeline tour. It has 11 segments across 10 components, one internal source gap (2:29–2:37) and browser QA passed offline. The `v001` manifest SHA is unchanged.
- Delivery `v003` repackages again after the final-review fixes: no phantom gaps for nested segments, and Play or a segment click during a model load keeps the tour running. `repackage` now re-verifies the bundle hashes and refuses refinement rounds. Browser QA passed. The `v001` and `v002` manifests are unchanged.
- The user checked v3 by eye: each component is intact with tolerable noise, and the camera paths follow the recording smoothly.

## E2: loop detection on `lantai3-videopanjang` — 24 November 2026

This attempt uses only the features from the v1 database. The matches are cleared and rebuilt with sequential matching (overlap 32), quadratic overlap and loop detection on 4 CPU threads, using the PyCOLMAP default FAISS vocabulary tree. That tree is cached at `models/colmap/vocab_tree_faiss_flickr100K_words256K.bin` (SHA-256 `96ca8ec8…`). Intrinsics are frozen from `component_000` and `min_model_size=10`.

- Attempt: `lantai3-videopanjang_E2_camera_A001`.
- 8,263 pairs verified.
- Matching took 26 s and mapping about 35 s.
- The seed database is unchanged.

| Diagnostic | v1 | E1 | E2 |
|---|---:|---:|---:|
| Accepted worlds | 17 | 10 | 6 |
| Frames in accepted worlds | 466 | 460 | 406 |
| Largest world | 92 frames, 175–213 s | 103 frames, 175–213 s | 208 frames, 3–246 s (5 separate runs) |
| Maximum residual median / P95 | 0.93 / 2.76 | 0.88 / 2.72 | 0.86 / 2.66 |
| Largest speed spike, relative to median | 9.10 | 1.50 | 1.91 |

E2 worlds, in seconds:

- `000`: 3–23 + 121–128 + 158–164 + 192–207 + 215–246
- `001`: 63–67 + 78–110
- `002`: 23–39
- `003`: 165–175
- `004`: 175–185
- `005`: 48–52

The large world is formed by loop links between time runs that are far apart. The strongest links, in shared 3D points between runs, are:

| Runs | Shared 3D points |
|---|---:|
| 158–164 and 192–207 | 301 |
| 158–164 and 215–246 | 136 |
| 3–23 and 192–207 | 135 |
| 121–128 and 158–164 | 102 |
| 121–128 and 192–207 | 87 |

**Not yet validated.** The five runs (camera path 3–17 units each) sit inside one area of about 9 × 9 units. This could be a real revisit, or a false loop closure caused by repeated corridors or doors. E2 is not used for depth or a tour until the matching frame pairs are checked manually.

Compared with E1:

- 54 fewer frames are accepted.
- The E1 world at 175–213 s splits into 175–185 and 192–207.
- The 23–39 and 165–175 splits remain.


## E1: intrinsics frozen on `lantai3-videopanjang` — 24 November 2026

This attempt reuses the features and matches from the v1 S03 database (`lantai3-videopanjang_4ef3b865_S03_camera_be16b898_A001`). It re-verifies 6,729 pairs with intrinsics frozen from `component_000` (OPENCV, focal ≈ 894/891 px, replacing the prior-free default of 2304 px). It then runs incremental mapping with `min_model_size=10` on 4 CPU threads, with no GPU.

- Attempt: `lantai3-videopanjang_E1_camera_A002`.
- The failed attempt `A001` is kept. It failed because PyCOLMAP 4.2.1 opens databases with `Database.open`.
- The seed database SHA-256 is unchanged (`32d22fd8…`).
- Correction: the `matching_policy` of attempt `A002` says `exhaustive`. That label comes from the CLI default. The features and matches actually come from the seed (sequential, overlap 32). Later seeded attempts record `mode: seeded` together with the seed's policy, and they refuse new matching options.

| Diagnostic | v1 baseline | E1 |
|---|---:|---:|
| Accepted worlds | 17 | 10 |
| Frames in accepted worlds | 466/654 | 460/654 |
| Largest world | 92 frames, 175–213 s | 103 frames, 175–213 s |
| Maximum residual median / P95, native pixels | 0.93 / 2.76 | 0.88 / 2.72 |
| Largest speed spike, relative to median | 9.10 (165 s) | 1.50 |
| Soft splits closed (003-004, 001-006, 007-000, 000-002) | — | 0 / 4 |

Accepted world spans after E1, in seconds: 3–23, 23–39, 47–52, 65–72, 78–110, 121–128, 149–164, 165–175, 175–213, 215–246.

- Compared with v1, E1 drops the fragments of 3–4 frames.
- The 110–121 and 130–138 s ranges are no longer accepted.
- The 121–128 and 149–164 s ranges are newly registered.
- The splits at 23, 165, 175 and 213 s are not at blur gaps, yet they remain. These are matching splits, the target of E2: quadratic overlap plus loop detection.
- The large speed spike disappears, which suggests that freezing the calibration reduces pose jumps. This is a consistency diagnostic, not accuracy in metres.
- No depth, mesh or tour was rebuilt from E1.


## Kamera pantry–workspace IT — 26 Oktober 2026

Video `lantai2_part4.MOV` diaudit pada 4 FPS: 555 frame asli dari rekaman sekitar 139 detik. CPU exhaustive matching mencakup 153.735 pasangan. Baseline mengembalikan satu world dengan 553/555 frame, tetapi pemeriksaan native COLMAP menemukan lonjakan lintasan sekitar 20, 62 dan 97,8 detik meski residual/calibration gate lulus. Frame sumber sekitar sambungan pertama tetap berurutan dan overlap; coverage tinggi saja tidak membuktikan tata ruang benar.

Eksperimen kalibrasi membaca cache baseline tanpa perubahan. Probe 13 pasangan mendukung pengujian lanjut dengan intrinsics hasil SfM; 78.506 pasangan cached diverifikasi ulang memakai dua worker satu thread sesuai profil, lalu incremental mapping dijalankan dengan empat thread dan ambang mapper/triangulasi semula. Tidak ada interpolasi frame, smoothing pose atau inference GPU.

| Diagnostik | Baseline | Kandidat kalibrasi |
|---|---:|---:|
| Observasi terdaftar | 553/555 | 553/555 |
| World diterima oleh gate kamera | 1 | 1 |
| Pantry / koridor / IT / kembali-tangga | 64 / 120 / 288 / 81 | 64 / 120 / 288 / 81 |
| Residual median / P95, piksel native | 0,6748 / 2,4734 | 0,6828 / 2,4951 |
| Lonjakan terbesar, kecepatan relatif / median lintasan | 407,72 | 1,44 |
| Shared track pada empat transisi bermasalah | 0 / 0 / 12 / 12 | 822 / 137 / 809 / 779 |

Lonjakan pada transisi yang sama turun menjadi sekitar 0,95–1,05 kali median. Semua transisi kandidat diperiksa untuk mencari lonjakan baru; hasil maksimum 1,44 kali median. Angka ini diagnostik konsistensi, bukan kecepatan fisik atau akurasi meter. Dua frame yang masih tidak terdaftar berada pada 124,506667 dan 124,956667 detik. Seluruh frame pantry, koridor dan workspace IT masuk world yang sama.

Probe awal gagal pada akses field resource dalam skrip diagnostik dan diperbaiki sebelum uji lengkap. Verifikasi ulang pertama selesai, tetapi guard inventaris menghentikan pemetaan karena salinan file utama SQLite tidak mencakup record WAL terakhir. Snapshot dipulihkan dengan SQLite backup; seluruh 153.735 record, byte fitur/keypoint/descriptor dan raw matching divalidasi identik dengan baseline, lalu semua hasil verifikasi dipakai ulang tanpa komputasi ulang. Attempt gagal tetap tersimpan; data sumber dan produk lama tidak diubah.

Kandidat `lantai2_part4_refine_4e1474fc_S03M_snapshot_9a363bea_A001` telah diperiksa dan diekspor sebagai kamera pinhole melalui `lantai2_part4_refine_4e1474fc_S03E_ready_cd68879d_A001`. Kontrak input inference memvalidasi pose, kalibrasi, identitas frame, dimensi dan hash seluruh 553 gambar undistorted. Bukti privat: `outputs/maintenance/lantai2-part4-camera-20261026/qa-calibrated/` (lokal).

Job E2E lanjutan `lantai2_part4_calib_1026` sudah terdaftar dan memakai audit/kamera hasil koreksi milik video yang sama. Pada checkpoint ini worker/controller melaporkan `waiting_resources`: GPU resmi index 1 dipakai Strata dan tidak memenuhi minimum 14 GiB bebas. Ini snapshot resource, bukan status live server. Setelah GPU tersebut tersedia, lanjut dengan `rtk proxy .venv/bin/python scripts/run_pipeline.py resume --job-id lantai2_part4_calib_1026`.

Belum ada depth/mesh/denah/HTML baru untuk take ini. Review kualitas tetap pending/unassessed dan skala relatif. Eksperimen ini belum menjadi fitur re-verifikasi kalibrasi otomatis pada pipeline default; pengujian geometri dari kamera baru dan validasi lintas rekaman masih diperlukan.

## Global architecture — 26 Oktober 2026

Branch `feature/global-architecture-alignment` menambahkan S06G setelah render komponen. Shared-frame camera centers dipasang dengan Umeyama Sim(3), lalu diperiksa dengan frame validasi terpisah, orientasi, conditioning dan cycle. GLB memakai `root_viewer × component_to_root × inverse(component_viewer)`; fixture memeriksa koordinat dan warna pada GLB asli. Kandidat gabungan hanya memuat world yang terhubung ke root; tahap ini belum global TSDF atau hole filling.

Kandidat terbaru `lantai3_aligned_1026/v001` selesai dari rekaman yang sama: 824/999 keyframe processed, 175 gap, satu grup gabungan (`component_001` + `component_003`) dan 10 world fallback. World utama belum tersambung; S06G memilih grup lain yang lolos validasi, tanpa memaksa posisi world utama. Dua area memakai 20 shared cameras: 14 fitting dan 6 validasi. Validation center max 0,0547% bentang lintasan bersama dan orientation max 1,615°. Ini konsistensi kamera, bukan akurasi meter/surface ground truth.

Delivery membawa `mesh/architecture.glb`, denah gabungan dan HTML offline dengan 11 pilihan. Semua 824 frame-ID tetap terwakili, dan 12 GLB lokal identik byte dengan kandidat dense sebelumnya. Sebanyak 41 artefak produk diverifikasi SHA/size; browser QA offline/mobile lulus tanpa error. Review tetap pending/unassessed; inspeksi manual source/render world utama masih menemukan bidang putih/floaters dan lubang, termasuk sekitar 215–224 detik. **Full-building reconstruction belum tercapai.**

Benchmark kamera CPU-only sudah selesai: baseline 370/502 keyframe, 18 accepted maps, largest map 79/502 (15,7%); dense 824/999, 16 accepted maps, largest map 287/999 (28,7%). Pipeline memilih 12 world lokal yang menambah coverage, lalu dua digabung sehingga HTML memiliki satu grup + 10 fallback. Reuse seluruh depth/mesh untuk tahap grouping terakhir; tidak ada inference ulang pada `lantai3_aligned_1026`. Profil opt-in yang sama disimpan pada `configs/pipeline.dense.yaml`.

Regresi terakhir connected-group: 282 tes Python, 279 lulus/3 skip; 12 tes alignment/GLB juga lulus di runtime geometri server yang dipin. Tujuh tes JS kalibrasi sebelumnya tetap berlaku untuk kode JS yang tidak berubah. Jalur positif GLB → denah → HTML juga diperiksa dengan fixture sintetis dan QA browser offline/mobile.

Uji reuse nyata `lantai3_global_1026` selesai tanpa inference baru: 370/502 frame, 17 komponen, tanpa kegagalan komponen, browser QA offline/mobile lulus. Hasil alignment `no_alignment`: tidak ada shared frame-ID pada 17 world yang masuk delivery. Tidak ada `architecture.glb` dummy. Laporan baru: `end_product/lantai3_global_1026/v001/reports/global-alignment.json` (privat/lokal). Hasil ini belum perbaikan visual atau full-building reconstruction; review pending, skala relatif.

Reuse sempat menolak world utama karena konfigurasi anotasi ditimpa worker duplikat pada sesi sebelumnya. Byte asli berhasil direkonstruksi dan dicocokkan tepat dengan SHA pada manifest surface sebelum dipulihkan. Byte yang berubah dibackup; mesh dan delivery final lama tidak diubah.

Regresi integrasi awal: 280 tes Python dijalankan, 277 lulus dan 3 skip backend; termasuk tes GLB nyata menggunakan pin Trimesh 5.1.1 di direktori dependency tes temporer, tanpa mengubah environment proyek. Tujuh tes JavaScript kalibrasi lulus. Uji kamera CPU `lantai3_dense_camera_1026` memakai frame asli 4 fps, sequential overlap64, SIFT longest-edge1600/max8192features; perbandingan dan kandidat hasilnya dicatat di atas.

## Riwayat sebelum 26 Oktober 2026

**Dokumentasi diperbarui 16 Oktober 2026.** Stack aktif: [TECHSTACK](TECHSTACK.md); prioritas: [ROADMAP](ROADMAP.md). Pengguna melaporkan job `lantai3_part1_1016_1525` selesai, overall OK. Status tetap completed/review pending/unassessed; pemisahan arsip tidak menjadi keputusan kualitas visual.

Angka resource, test count dan status run di bagian riwayat adalah snapshot pada tanggal eksperimen, bukan keadaan live server. Bukti regresi dashboard terakhir: verification.json (`../outputs/dashboard_qa/verification.json`, lokal),246tes lokal (242lulus,4dilewati),74tes server; input/progress/output desktop/mobile dan unduhan ZIP lulus. Hasil cache acuan tidak membuktikan keberhasilan rekaman independen.

## Room tour ArchiCon —16 Oktober2026

Pengguna meminta desain HTML yang selaras dashboard dan merepresentasikan arsitektur/interior. Template kini memakai Carbon Gray100/Plex, sidebar komponen dengan thumbnail denah asli, viewport charcoal, kontrol potongan model, timeline kamera dan lembar denah terang. Kalibrasi/JSON berada pada tampilan denah; font dan lisensi OFL embedded. Header menghitung252frame-ID unik, sedangkan hitungan kamera per world tetap ditampilkan sesuai data (dapat beririsan).

Hasil `end_product/lantai3_part1_1016_1525/v002` dibangun dari bundle terverifikasi tanpa inference baru. Seluruh embedded data mesh/kamera/denah identik dengan v001;16artefak selain HTML identik. Sebanyak225file produk sebelumnya tetap cocok SHA; hanya latest pointer job berubah menjadi v002. Packet review baru mengikat `review-bundle-v002.json`; review/bundle v001, stage numerik, registry dan durasi rekonstruksi dipertahankan. Status tetap completed/review pending/unassessed.

QA offline seluruh4komponen, playback/gap stop/lookaround, keyboard tab, evidence overlay, pengukuran/kalibrasi/JSON/SVG serta lebar320–1440px lulus tanpa pageerror/overflow. HTTP/CSP memuat font embedded dan ZIP terbaru cocok v002. Suite lokal258tes:254lulus/4dilewati;7tes JS kalibrasi lulus. Fixture audit historis pada satu tes kini dibaca dari arsip jika path aktif tidak tersedia, sehingga pemisahan arsip tidak membuat regresi tersebut terlewati. [Panduan dan bukti](ROOM_TOUR.md).

## Pemisahan eksperimen closed —16 Oktober2026

Pengguna menyetujui arsip dingin setelah analisis dependensi. Sebanyak83entri/2.161GiB/2.988file di laptop dan141entri/12.768GiB/15.728file di server dipindah dengan rename no-overwrite ke `outputs/archive/experiments_2026-10-16/{flat,jobs}/`. Semua file arsip cocok SHA/mode/mtime/struktur dengan manifest sebelum move; tidak ada data eksperimen dihapus. Manifest asli dan registry historis tidak diedit; resume/reuse/refinement lama perlu restore. Produk final tetap di end_product, termasuk PART1. Delapan versi final yang belum ada di server dibackup dan dicek terhadap manifest; kini18versi cocok pada kedua host. Panduan restore (`docs/OUTPUTS_ARCHIVE.md`, dihapus 15 Desember 2026).

Job pengguna tetap completed/review pending/unassessed. Seluruh produk, numerical artifacts, konfigurasi/review/status job dan registry tetap cocok hash; satu `dashboard-snapshot.json` berubah karena monitoring saat lock arsip dipegang, bukan perubahan rekonstruksi. Diagnosis SSH dari satu status probe yang terhalang sandbox dipertahankan di evidence audit; retry dengan akses jaringan berhasil. History ArchiCon hanya memuat job pengguna. Cek90artefak bundle,15registry+target stage server,17artefak final via HTTP, ZIP CRC dan rebuild HTML dengan SHA identik lulus tanpa inference atau layanan agent.

Regresi baru:257tes lokal,253lulus/4dilewati;11tes arsip server lulus, termasuk apply/restore, interruption recovery, no-overwrite, path/symlink protection, hash mismatch dan lock aktif. Bukti: verifikasi pelaksanaan (`../outputs/documentation_audit/outputs-retention-2026-10-16/execution-verification.json`, lokal). Review visual formal dan penyelarasan desain output HTML belum dilakukan dalam pengarsipan.

## Dashboard ArchiCon

Dashboard localhost dark mode mengikuti DESIGN.md dengan font IBM Plex lokal:
input video/upload streaming, history legacy/nested, progress stage nyata dan
preview QA, hasil room tour/denah/mesh serta paket ZIP. Controller detached memakai
kernel lock yang diwariskan sehingga restart browser/backend tidak membuka job kedua.
Review tetap manual, tidak ada layanan model/agent otomatis. Command dan batas
operasional: [ARCHICON.md](ARCHICON.md).

Uji HTTP nyata `archicon_cache_001` memakai cache terpercaya dari video asli,
bukan inference fresh: hasil `end_product/archicon_cache_001/v001`,286/302frame,
dua komponen, browser QA lulus, review pending/unassessed. Desktop/mobile dashboard
lulus tanpa pageerror/overflow; bukti di `outputs/dashboard_qa/`. Rekaman independen
kemudian selesai menurut pengguna, overall OK; verifikasi pengarsipan memeriksa integritas dan akses produk, bukan review geometri.


## Perapian folder job —16 Oktober2026

Job baru memakai layout_version2: `outputs/jobs/<job>/config`, `stages/<stage>/<run_id>`,
`logs`, `qa` dan `review`. Produk di `end_product/<job>/vNNN` dengan latest pointer.
Run registry immutable `outputs/.run-index` ditransfer berdasarkan hash; numerical
stage CLI memakai resolver yang juga mendukung direktori datar lama.
Dokumen utama pindah ke docs dengan pointer root; README utama diringkas, catatan
pengembangan historis disimpan pada DEVELOPMENT.md. Tidak memindahkan/menghapus
hasil legacy atau mengubah PART1.

Regresi nyata: `layout_cache_001` berhasil packaging/QA286frame tanpa inference;
aplikasi JSON test needs_human_review membuat v002 dengan byte produk identik,
bukan penerimaan kualitas visual. `layout_smoke_001` menjalankan seluruh stage
fresh60/60 dengan registry, konfigurasi/log/stage nested, QA offline/mobile lulus.
Resume job nested maupun legacy diperiksa. Smoke baru tetap review pending.
Bukti perapian akhir: `outputs/jobs/layout_smoke_001/layout-verification.json`.

## Uji numerik fresh dan refinement nyata

Pengguna menghentikan Strata sementara; RAM available naik menjadi48,96GiB.
Pipeline tetap memakai hanyaGPU0 dan batas resource yang sama.

- `part2_smoke_001`: resource gate lolos, tetapi klip25–37s didominasi dinding
  lorong dan SfM menolak seluruh initial pair; tidak ada peta palsu yang diteruskan.
- `part2_smoke_002`: registrasi dilakukan sebelum transcode selesai; checksum
  menolak file yang berubah. Run gagal dipertahankan sebagai diagnosis.
- `part2_smoke_003`: klip15–45s, durasi30,013317s,60/60keyframe. Keenam stage
  audit/kamera/DA3/TSDF/render/export benar-benar dijalankan tanpa reuse rekonstruksi.
  HTML offline/mobile lolos QA; peak sampledRSS2,422GiB danGPU6,217GiB.
- Review manual meminta dua kandidatS06 dengan kamera/depth tetap. Kedua kandidat
  menjalankan surface/render/export dan QA nyata; tidak ada kamera/DA3/GPU rerun.
  Stricter menambah hole lokal, coarser tidak menunjukkan peningkatan material.
  Baseline dipertahankan pada `end_product/part2/part2_smoke_003/v003`, kualitas
  `accepted_partial` hanya untuk scene klip/draft relatif, bukan seluruh ruangan.
- `part2_full_001`: video penuh melalui18stage numerical tanpa reuse rekonstruksi,
  302keyframe/280processed/22gap, lima world terpisah, QA offline/mobile/semua
  komponen lulus. Ini bukti cold-run video→mesh/denah/HTML, bukan hasil terbaik.
- Matching sequential membuat peta lebih terpecah daripada baseline exhaustive
  lama dengan feature budget sama. Default kini `matching:auto`: exhaustive
  hingga400keyframe aktual (maks79.800pasangan), sequential di atasnya. Explicit
  override tersedia. Suite lokal228tes,224lulus/4skipped setelah perubahan.
- `part2_full_002`: perbandingan matcher selesai; hanya audit fresh run001 dipakai
  ulang, kamera/depth/mesh baru.283/302processed,19gap, satu world utama283frame
  dibanding world terbesar sequential158. Export mesh detail4.090.024triangle dan
  viewer582.237triangle. HTML offline/mobile lulus, review manual `needs_capture`;
  hasil `end_product/part2/part2_full_002/v002`. Tidak mengklaim semua interior lengkap
  atau lebih lengkap dari arsip286/302yang masih memiliki entrance-local.
- Ditemukan metadata kandidat yang kehilangan diagnosis peta kamera ditolak saat
  reuse. Perbaikan meneruskan `failed_components` upstream ke job/bundle kandidat.
  Tes mereproduksi kegagalan sebelum fix; probe nyata `part2_metadata_001`
  memeriksa preservasi diagnosis dengan hanya exporter/QA, tanpa inference baru.
  Suite final229tes,225lulus/4skipped; hasil server dan checksum dicatat pada
  `outputs/part2_full_002/final-verification.json`.

Bukti: `outputs/part2_smoke_003/verification.json`, `REFINEMENT_REVIEW.md`,
`refinement-comparison.json`, `server-execution.json`; full cold-run:
`outputs/part2_full_001/verification.json`. Timestamp smoke adalah waktu klip;
`input-derivation.json` menyimpan offset15s terhadap video acuan.
Pada tahap eksperimen di atas belum ada rekaman independen atau ukuran lapangan; laporan uji independen berikutnya dicatat di bagian terbaru. Tidak ada klaim semua interior lengkap.

## Riwayat — 15 Oktober 2026

## PART2: orchestrator dan review manual

Update setelah pengguna meminta lanjut: review manual visual baseline selesai.
Laporan lengkap (`../outputs/archive/experiments_2026-10-16/flat/part2_cache_001/MANUAL_REVIEW.md`, lokal) mencatat tujuh temuan:
entrance-local fragmentaris, interior berkaca belum terbukti lengkap, objek area
kerja melebur/tertutup orang, gap akhir, cacat lokal lorong, denah belum semantik,
dan skala belum diukur. Keputusan `needs_capture`; versi v003 menambahkan review
pada byte produk v002 yang sama. Tidak ada klaim perbaikan geometri/refinement.

Resource server diperiksa lagi: RAM available sekitar 6 GiB, gate 8 GiB belum
terpenuhi. Pemakai terbesar `strata` PID3052441 di `/srv/other-project`,
RSS/PSS sekitar41,78GiB; parentPython3052421, launcherstart-strata.sh3052419.
Informasi disampaikan kepada pengguna yang akan mengosongkan kapasitas.
Tidak menghentikan proses lain, menurunkan gate atau memakai GPU1.

`scripts/run_pipeline.py` menyediakan run/plan/status/resume/prepare-review/apply-review.
Worker server detached menyimpan state dan attempt; source/input/output diverifikasi
hash, hanya GPU0 terpilih, CPU stage menyembunyikan CUDA. Pose ekstrem dikarantina
per frame; data failure komponen dilaporkan tanpa membuang komponen valid lain.

Keputusan pengguna: **review manual, jangan otomatis karena usage limit**.
Seluruh fungsi pemanggilan Codex reviewer otomatis dihapus. Pipeline hanya
menyiapkan gambar, prompt, schema dan fingerprint. Review JSON dapat menerapkan
preset S06/S07 maksimal 2 ronde × 2 kandidat, lalu berhenti lagi untuk review manual.
Resume transaksi refinement/resource wait diuji tanpa pemanggilan model.

Regresi cache nyata `part2_cache_001` memakai video dan kamera/depth/mesh lama
yang lolos validasi. Delivery v002 (`../end_product/part2/part2_cache_001/v002/README.md`, lokal)
berisi GLB detail, denah dan HTML offline; `review_status=pending`,
`quality_status=unassessed`, `scale_status=relative`. 302 keyframe, 286 processed,
16 gap; bukan rekonstruksi seluruh interior lengkap. v001 adalah snapshot sebelum
kebijakan manual baru dan tetap disimpan; PART1 tidak diubah.

Browser QA v002: offline reload, dua komponen, denah, mobile 390px tanpa overflow
dan tanpa page error. Simpan→reset→muat kalibrasi JSON diuji nyata di browser;
kalibrasi satu komponen tidak mengubah komponen lain. Jarak uji sintetis hanya
untuk QA, bukan ukuran lapangan dan tidak diterapkan pada default delivery.

Smoke fresh `part2_smoke_001` memakai klip 12 detik turunan video acuan.
Audit selesai; tahap kamera tertahan `Host MemAvailable below required 8 GiB`.
Resume menghasilkan `waiting_resources`, tidak menurunkan gate atau memakai GPU1.
Belum ada bukti numerik fresh sampai output atau video independen. Kegagalan semua
komponen belum menghasilkan paket visual lengkap; periksa log diagnosis.

Hasil tes dan checksum regresi sebelum review disimpan di
`outputs/part2_cache_001/verification.json` setelah verifikasi akhir.
Checksum v003 dan penerapan review: `outputs/part2_cache_001/manual-review-verification.json`.
Uji manual refinement numerik nyata, PnP generik, semantic floorplan, anotasi kaca
dan dimensi terverifikasi masih pekerjaan berikutnya. Lihat [WORKFLOW](../WORKFLOW.md).

## Riwayat — 14 Oktober 2026

## Hasil historis — 14 Oktober: seluruh timeline video acuan diproses

Seluruh302keyframe dicoba untuk kamera.283frame pada global map utama dan3frame
entrance-local sudah melalui depth, filtering, TSDF dan actual-triangle rendering.
Enam belas frame tanpa pose valid ditampilkan eksplisit pada video review, bukan
dihapus. Semua delapan area timeline mempunyai view terproses; interior unseen
dan sambungan area masuk tetap belum lengkap.

GLB environment utama — 76,76MiB (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/room-full.glb`, lokal) ·
GLB area masuk — world lokal terpisah (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/entrance-local.glb`, lokal) ·
Video review seluruh take — 7,29MiB (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/full-video-review.mp4`, lokal) ·
Laporan cakupan (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/report.json`, lokal).

Bukti visual Overview full-video mesh (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/overview.png`, lokal)

| Area timeline | Keyframe dicoba | View dirender |
|---|---:|---:|
| 0–7s, area masuk | 14 | 4 |
| 7–24s, akses kantor/open area | 34 | 34 |
| 24–56s, lorong | 64 | 63 |
| 56–82s, area belakang/jendela | 52 | 52 |
| 82–117s, meja kerja berpenghuni | 70 | 70 |
| 117–120s, penyimpanan/transisi | 6 | 6 |
| 120–143s, koridor/ruang berkaca | 46 | 46 |
| 143–150,84s, foyer/tangga | 16 | 11 |

Jumlah view bukan persentase ruangan lengkap. Ruang berkaca hanya terlihat dari
koridor; bagian di balik orang/furnitur dan tangga lebih jauh tidak teramati.
Prioritas rekaman tambahan: **0–7s** sambil berjalan dan overlap ke koridor;
**120–143s** masuk ke setiap ruang berkaca; **148,79–150,84s** lanjutkan tangga
dengan overlap. Area berpenghuni82–117s sebaiknya direkam lebih kosong bila ingin
geometri meja/kursi yang tertutup orang. Frame55,93s gagal, tetapi tetangganya ada.

Koreksi penting: camera_full001 memiliki satu pose59,85s sejauh~75.000unit relatif,
meski video bergerak sedikit. Fixed-mapPnP memulihkannya dengan184inliers,
median1,347/P953,391px; langkah kamera tetangga0,124 dan0,085unit. Kamera/K/images
lain tetap sama; original map/database hashes identik. Derived camera component
baru dipakai untuk mengulang seluruh depth/fusion/render. Surface_full001 dan
render_full001 disimpan sebagai diagnosis, **tidak dipilih**.

Hasil terpilih: `camera_corrected_001` → `depth_full_002` → `surface_full_002` →
`render_full_002`, ditambah entrance-local. Mesh utama3.964.088triangle/2.057.281
vertices; strict comparison3.530.113triangle. Bounds kembali pada extent ruangan
yang masuk akal, bukan outlier puluhan ribu unit. Semua komponen mesh tetap ada;
tidak ada smoothing/fill/prune. Coverage mode mempertahankan depth unsupported
yang tidak contradicted sebagai uncertain. Warna dan detail masih kasar.

GPU inference main peak sampled6,217GiB; host2,60GiB;24windows16view. Corrected
fusion CPU peak4,078GiB; render1,114GiB, tanpaGPU. Seluruh pekerjaan memakaiUUIDGPU0
untuk DA3 dan4CPUthreads; GPU1 tidak dipakai. Higher-resolution sequentialSfM dicoba
tetapi memecah peta dan tidak memulihkan gap; tidak dipilih.

166tests server geometry lulus; laptop163lulus/3backendskipped. Video final memiliki
302frame,560×566,2fps/151detik; source timestamp asli ditampilkan. Presentasi ini
tidak mengubah durasi150,84s/timingPTS sumber. Status paket `partial_reconstruction_delivered`:
all-frame accounting selesai, **full-room reconstruction complete=false**.

Bukti visual Source/render sepanjang peta utama (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_full_delivery_001/full_path_review.jpg`, lokal)

## Riwayat: audit lubang dan fusion pilot

Audit triangle asli dan lima variasi cached-depth selesai. Kandidat sementara
**voxel1,5× / truncation8vox / confidenceq10** mengurangi lubang kecil pada dinding.
Depth,52 TRAIN, kamera global dan semantic masks tetap; DA3 tidak dijalankan ulang.

GLB utama (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_fusion_review_001/room-pilot-improved.glb`, lokal) (27,16 MiB) ·
Alternatif coverage q0 (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_fusion_review_001/room-pilot-coverage-q0.glb`, lokal) (19,24 MiB) ·
Review lengkap (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_fusion_review_001/review.md`, lokal) ·
Angka dan input hashes (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_fusion_review_001/comparison.json`, lokal).

Bukti visual Original, reference, dan lima variasi (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_fusion_review_001/comparison.png`, lokal)

| Ukuran pada delapan view development | Reference | Kandidat 1,5×/8vox/q10 |
|---|---:|---:|
| Mean triangle-ray coverage | 89,85% | 91,16% |
| Visibility crop dinding kiri | 98,98% | 100,00% |
| RGB MAE common-hit /255 | 15,787 | 15,975 |
| Triangle count | 3.767.043 | 1.407.316 |
| Components | 12.519 | 1.524 |
| Boundary length unit relatif | 3.078,95 | 790,11 |

Crop100% bukan seluruh dinding selesai. Boundary length turun74,34%, tetapi
mencakup perimeter/intentional exclusions dan berubah saat tessellation lebih
kasar; bukan persentase lubang tertutup. MAE sedikit memburuk. Area kosong besar,
blur warna dan risiko bridging dari truncation lebar tetap ada. Belum ground truth
atau skala meter.

q0 mendapat coverage96,25%; dibanding q10 pada voxel2×/trunc4 identik, components
naik2,73× dan MAE naik0,537/255. Simpan sebagai alternatif coverage, belum geometri
utama. Delapan query tetap tidak dimasukkan ke depth/map/fusion, tetapi kini dipakai
memilih hyperparameter; evaluasi akhir butuh unseen views.

Double-sided menambah mean internal coverage hanya0,052percentage point; speckle
internal adalah missing geometry. Dari luar, double-sided membantu menampilkan
permukaan belakang. Review GLB memakai satu rigid root transform dan double-sided
material; binary geometry tetap identik dengan source. Semua run lama dipertahankan.

Kelima fusion dan keenam audit final exit0; CPU4thread, sampled fusion peak≤1,82GiB,
GPU process usage0. Runtime/watchdog/source snapshots tercatat per run.
Reference001 mendahului penguatan provenance; reference002 dipakai comparison.
Dukungan K integer ditambahkan setelah audit, tanpa mengubah input K float aktual.

Berikutnya: bounded higher-resolution depth benchmark pada subset TRAIN, confidence
adaptif/coverage dan high-resolution RGB. Full take/optimized splat masih pending.

## Riwayat: depth pilot dan TSDF awal

Seluruh 52 frame training pilot 15–45 detik sudah diproses dalam empat window 16, stride 12.
64 prediksi mentah dipertahankan;52 output unik dipilih dari window terdekat pusatnya,
tanpa merata-ratakan depth atau menggabungkan translasi chunk. Global camera tetap.

| Run | Hasil |
|---|---|
| `l2bp3_depth_resource_001` | Satu window 16 lolos sebelum full pilot |
| `l2bp3_depth_pilot_001` | Empat window,52 depth unik;GPU process sample 6,217GiB;host peak 3,857GiB |
| `l2bp3_masks_002` | Polygon glazing yang ditinjau + 52 person boxes manual di 33 frame + 1 detector box;mask tetap incomplete |
| `l2bp3_filter_002` | Mean coverage 87,09% setelah spatial masks → 85,38% setelah multi-view; tanpa flag kehilangan >50% base |
| `l2bp3_tsdf_001` | Dua mesh triangle berwarna PLY/GLB,CPU 51,74detik,peak RAM 3,318GiB |

GLB untuk review (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/room-pilot.glb`, lokal) (96,7 MiB) ·
GLB world asli (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/filtered.glb`, lokal) (73,7 MiB) ·
PLY (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/filtered.ply`, lokal) (144,3MiB) ·
Report (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/report.json`, lokal)

Bukti visual Perbandingan TSDF (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/reports/mesh_review.png`, lokal)

| Surface | Vertices | Triangles | Components | Bagian triangle pada komponen terbesar |
|---|---:|---:|---:|---:|
| Spatial baseline | 2.130.408 | 3.997.957 | 12.969 | 91,74% |
| Multi-view filtered | 2.005.959 | 3.767.043 | 12.519 | 92,81% |

Struktur lorong, lantai, dinding dan plafon terlihat, tetapi mesh masih kasar dan
terbuka: filtered memiliki 250.095boundary-or-nonmanifold edges dan vertex-manifold
false. Semua komponen dipertahankan. Ini bukan mesh collision/watertight atau hasil
optimized splat. Warna vertex berasal dari 280×504processed RGB, belum texture atlas
resolusi tinggi. Jumlah triangle bukan bukti akurasi/detail. Preview menampilkan
100k sampled surface vertices, dengan transform display global tercatat; geometri
asli tidak diubah. GLB review memakai satu transform rigid global menuju estimated
Y-up; transform dicatat pada `reports/viewer_export.json`, tanpa konversi scale
atau koreksi per-frame. Scale tetap relatif.

Overlap 12 frame memiliki median depth ratio 0,975–0,995 dan 98,5–99,8%pixel agreement
dalam toleransi 10%. Shared four-view smoke dibandingkan pada frame/RGB/K yang sama.
Root memverifikasi seluruh 64 raw depth/scale sama persis dengan output aligned dan
w2c global. Ini konsistensi internal model, bukan ground truth.

Filtering memakai validity, conservative people/glass exclusions, confidence q10,
relative 8%depth-edge threshold, lalu empat temporal neighbors dengan toleransi Z 12%.
Permukaan tertutup objek dicatat occluded; tidak dihitung sebagai contradiction.
Unsupported coverage juga dicatat terpisah. Normals unit menghadap kamera tersimpan.
Detektor SSDLite hanya menemukan satu orang; 52 bbox manual ditambahkan setelah
inspeksi agar orang kecil/terhalang tidak dianggap terdeteksi otomatis.

Open3D 0.20 gagal pada fixture plane karena regresi block activation float32 depth.
Environment `.venv-geometry` terpisah memakai 0.19.0; fixture plane serta semua 119 tes
server lulus. Laptop 119 tes selesai,dua backend tests dilewati. Inference tetap pada
runtime asalnya. [Laporan upstream](https://github.com/isl-org/Open3D/issues/7592)

Review mesh (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_tsdf_001/reports/manual_review.md`, lokal) ·
Coverage filter (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_filter_002/report.json`, lokal) ·
Depth windows (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_depth_pilot_001/report.json`, lokal)


Riwayat tahap sebelumnya di bawah tetap dipertahankan. Kamera/fusion memakai CPU;
DA3 memakaiGPU0. GPU1,
source proyek lama, serta checkpoint cache tidak diubah.

| Tahap / run | Hasil | Batas klaim |
|---|---|---|
| `preflight_004` | Resource pass; empat snapshot cache ada dan ukuran/config sesuai; PyCOLMAP 4.2.1 tercatat | Snapshot sebelum smoke: `inference_ready=false`; kernel splatting belum diuji |
| `l2bp3_audit_local_002` | 9.045 source frame → 302 keyframe; 242 train/60 validation; portrait 1080 × 1920 | Sharpness/exposure merupakan proxy; semantic masks belum dibuat |
| `legacy_l2bp3_001` | 429 cache frame dipetakan ke JPEG; sembilan spot check korelasi >0,999 | Timestamp filename perkiraan; raw scale relatif; visual-only |
| `l2bp3_camera_pilot_002` | 52/52 train frame diregistrasi; median 0,721 px, P95 2,487 px native; 3.658 sparse points | Scale relatif; delapan validation view dilokalisasi pada run terpisah; belum mesh |
| `l2bp3_validation_opencv_002` | 8/8 fixed-map query pose; median0,965px/P953,270px; map/database utuh | Localization tidak membuktikan physical calibration atau kualitas rendering |
| `l2bp3_camera_comparison_002` | SIMPLE_RADIAL juga lolos; OPENCV dipertahankan sementara | Track/inlier berbeda; cross-model trajectory masih berbeda |
| `l2bp3_da3_smoke_001` | DA3-LARGE lokal,4×504×280;depth seluruhnya finite/positif | Empat-view runtime/kontrak numerik, bukan depth pilot penuh atau mesh |

## Input dan seleksi

Source `raw_videos/lantai2_B_part3.MOV`, durasi 150,84 detik, hash
`2247b1b154b1f26dd4f85e90ca3a5d8afb28a73bf76348964448c1b44cff1955`.
Salinan server identik. Rotasi display diterapkan sekali dan frame memakai decoder
PTS aktual. Sampling memilih citra paling tajam per window 0,5 detik. Sebanyak 34
frame berskor sharpness relatif rendah dipertahankan; gap maksimum 0,968334 detik.

Split tetap berdasarkan blok temporal 2 detik, seed 7. Pilot 15–45 detik berisi
52 train/8 validation. Lima halaman contact sheet pilot telah ditinjau; segmen
belokan dan dinding rendah tekstur dipertahankan. Kaca/orang dicatat untuk masks.
Stress segment 110–140 detik punya contact sheets, namun belum direkonstruksi.

- Audit video (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_audit_local_002/reports/video_audit.md`, lokal)
- Review capture (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_audit_local_002/reports/manual_review.md`, lokal)
- Baseline legacy dan keterbatasan (`../outputs/archive/experiments_2026-10-16/flat/legacy_l2bp3_001/baseline_review.md`, lokal)

## Kamera pilot

PyCOLMAP CPU 4.2.1, OPENCV single-camera, native RGB, feature extraction longest
edge 960, exhaustive matching terbatas 52 train frame, lalu bundle adjustment.
Ambang residual dinyatakan dalam **native image pixels**, bukan feature pixels.
Run terakhir punya 22.501 observations; median 0,721252 px, P95 2,487344 px.
Dua kandidat model saling overlap; candidate count tidak berarti jumlah komponen
graf terputus. Connectivity graf belum dihitung terpisah.

Focal hasil BA sekitar fx=890,58/fy=889,36 pada gambar 1080 × 1920. Lens 0,5x tetap
berdasarkan keterangan pengguna; focal hasil fitting bukan verifikasi metadata
lensa atau akurasi metric. RGB undistorted berukuran 1078 × 1927 dengan K baru,
cx=539/cy=963,5. Pose diekspor OpenCV c2w, +x kanan/+y bawah/+z depan, world relatif
tanpa gravity/yaw alignment. Native K tidak boleh dipakai menggantikan K undistorted.

Plot menunjukkan belokan lalu lintasan memanjang, sesuai urutan capture. Tidak
terlihat loncatan terisolasi pada speed relatif; gap train akibat blok validation
menjelaskan dua langkah panjang. Ini review kontinuitas, bukan pengukuran drift
terhadap ground truth. Cloud dalam plot dibatasi percentile 1–99%; file sparse
asli tetap lengkap.

Bukti visual Lintasan kamera dan sparse map (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_camera_pilot_002/reports/camera_review.png`, lokal)

- Report pilot terakhir (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_camera_pilot_002/report.json`, lokal)
- Kamera undistorted (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_camera_pilot_002/undistorted/cameras.json`, lokal)
- Plot SVG (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_camera_pilot_002/reports/camera_review.svg`, lokal)
- Preflight terbaru (`../outputs/archive/experiments_2026-10-16/flat/preflight_003/preflight.json`, lokal)

Pilot terakhir selesai sekitar 12,23 detik, child peak RSS 724.640 KiB (~0,69 GiB),
empat thread dan `CUDA_VISIBLE_DEVICES=""`. Angka ini khusus pilot CPU, bukan
estimasi kebutuhan DA3/full take. Run 001 dan 002 sama-sama melewati gate; sparse
point count/K sedikit berbeda pada mapping multithread walau seed disimpan.

## Validation dan kalibrasi alternatif

OPENCV dan SIMPLE_RADIAL sama-sama meregistrasi52/52train frame dan menerima8/8
validationquery pada map tetap. OPENCV terbaru:1.530inliers,median0,965/P953,270px;
radial:1.537inliers,0,964/3,315px. Tidak ada BA, query triangulation, atau optimasi
scene memakai validation RGB. Original database/map hashes tetap identik.
OPENCV validation di-undistort pada K/grid training yang sama; empat OpenCV thread
sudah ditegakkan dan diverifikasi. Native-only radial juga tersedia.

Model berbeda memakai track/inlier berbeda. Alignment lintasan berbasis orientation
masih berbeda rotation median2,46°/P957,45°, sehingga physical calibration/drift
belum tervalidasi. OPENCV menjadi pilihan sementara karena train residual lebih
rendah, heldout residual hampir sama, serta rectified grid siap.

Perbandingan kamera (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_camera_comparison_002/comparison.md`, lokal) ·
Validation OPENCV (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_validation_opencv_002/report.json`, lokal) ·
Validation radial (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_validation_radial_001/report.json`, lokal)

## Smoke DA3 yang benar-benar dijalankan

DA3-LARGE snapshot lokal dimuat pada `.venv-inference`, source vendor part2,
NumPy1.26.4/PyTorch2.11.0+cu130. Environment merupakan salinan runtime lama dan
masih mewarisi package sistem/user; bukan environment hermetik. Bobot tidak diunduh
ulang. API/source/weightsSHA256 tercatat pada manifest. GPU0 UUID diisolasi menjadi
logicalcuda:0; GPU1 tidak digunakan.

Input empat train view20,08/22,15/24,02/25,58detik memakai RGB undistorted dan w2c/K.
Output empat depth/confidence280×504 serta processedRGB tersimpan pada NPZ.
Seluruh depth finite/positif. API alignment scale0,2773489702; depth dibagi scale
tersebut agar mengikuti unit map input. Raw predicted E/K disimpan sebelum API
menggantinya dengan input conditioning. Kesamaan output E dengan input bukan
bukti akurasi AI; depth tetap optical-axisZ relatif, bukan meter.

Peak PyTorch allocated2,665GiB/reserved3,561GiB; host ru_maxrss3,854GiB;
supervisor sampledGPUprocess3,875GiB. Empat CPU thread, satu OpenCV thread, dua
preprocessing thread. Model forward~0,97detik; seluruh supervisor run~12,89detik.
Process keluar0 tanpa abort dan GPU0 tidak meninggalkan compute process. Peak
sampled bukan batas atomik atau jaminan window 16/fulltake muat.

Bukti visual Smoke RGB, depth, confidence (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_da3_smoke_001/reports/depth_review.png`, lokal)

Dinding/lantai/plafon dan furniture besar terlihat pada depth. Kaca, orang, objek
tipis, dan batas diskontinuitas belum diberi masks. Confidence mentah1–9,7 bukan
probabilitas terkalibrasi. Median relative Z disagreement terhadap sparse training
tracks3,0–10,7% perview merupakan diagnostik internal, bukan ground-truth error.

Report smoke (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_da3_smoke_001/report.json`, lokal) ·
Review visual (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_da3_smoke_001/reports/manual_review.md`, lokal) ·
Diagnostik sparse Z (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_da3_smoke_001/reports/sparse_depth_agreement.json`, lokal) ·
Supervisor metrics (`../outputs/archive/experiments_2026-10-16/flat/l2bp3_da3_smoke_001/supervisor_metrics.json`, lokal)

## Verifikasi dan provenance

Suite sebelumnya166tes; tambahan denah/tour menambah6tes kontrak geometri dan
ekspor. Hasil fresh tersimpan di laporan verifikasi paket tour. Suite mencakup GPU remapping/resource gate,
PTS/rotasi/VFR, seleksi/split, cache legacy, pose/K/reprojection, run collision,
failure status, dan larangan memakai audit upstream yang belum selesai.
Tambahan audit triangle mencakup backside/farther front-face visibility,
GLB material/binary preservation, fixed-camera/map provenance dan ablation pair.
Review independen run 001 menghitung ulang residual dari binary COLMAP, memeriksa
invers pose, dan hash/dimensi seluruh native serta undistorted images.
Temuan status upstream dan pelabelan model kandidat sudah diperbaiki; run 002
membuktikan pipeline hasil perbaikan berjalan.

Run menyimpan source hashes, config, frame hashes, dan status. Repository lokal
serta server belum memiliki commit/remote. Output tidak masuk Git; source
allowlist disinkronkan terpisah dari artefak. Run audit 001 yang gagal akibat batas
parser FFmpeg disimpan dengan status failed; ekstraksi balanced expression sudah
diperbaiki dan diuji sebelum audit 002. Tidak ada overwrite run lama.

## Rencana pada 14 Oktober — rujuk ROADMAP untuk prioritas sekarang

1. Review denah draft dan HTML offline; ambil ukuran nyata segmen yang jelas,
   kalibrasi dan periksa beberapa jarak lain. Komponen masuk terpisah.
2. Review holes, double surfaces dan fragments pada mesh asli; evaluasi perubahan
   depth/masks/voxel dengan split dan viewpoint tetap. Belum prune/fill secara otomatis.
3. Benchmark depth resolution lebih tinggi secara bounded untuk detail, atau
   integrasikan high-resolution RGB pada optimized surface/splat setelah adapter siap.
4. Uji compiler/rasterizer Blackwell forward/backward sebelum training splat/mesh.
5. Orchestrator kini tersedia dengan review manual; uji fresh tertahan resource.
   Full take acuan diproses dengan gap yang dilaporkan; MapAnything masih opsional.

## Denah dan HTML offline —14Oktober2026

`outputs/l2bp3_room_tour_005` adalah paket terbaru. SVG/PNG menampilkan irisan
geometri aktual, kandidat garis berulang dan lintasan kamera. Input SHA diperiksa
terhadap render manifest; scene transform diterapkan sekali. Viewer utama585.455
segitiga,278.997vertex; sumber detail3.964.088segitiga tetap immutable.

Satu `room-tour.html` membundel Three.js, mesh dan bukti denah; tanpa backend/CDN.
283kamera utama +3pintu masuk, komponen tidak digabung. Kalibrasi browser adalah
draft per-komponen dan sesi, belum ada acuan lapangan. SVG unduhan menyimpan skala draft dan segmen pilihan.
Test kontrak mencakup orientasi, irisan, floor estimate, preservasi COLOR_0,
kalibrasi invalid/overflow dan observer di luar batas mesh. Run001 gagal akibat
konversi warna Trimesh;002–004 menyimpan iterasi sebelum perbaikan kanvas denah.
Tidak ada rerun DA3/GPU atau perubahan model/video/mesh sumber.
