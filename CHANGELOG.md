# Changelog

Completed changes are recorded here. Versions describe source checkpoints; private reconstruction products keep their independent `vNNN` delivery versions.

## [Unreleased]

### Hybrid pipeline: one world per video (branch `feat/hybrid-pipeline`) — 2026-12-10 to 2026-12-15

- **Hybrid is the only pipeline path** (user decision 2026-12-08). Every new job ends in one fused world per video: COLMAP + DA3 give the geometry, LingBot-Map v1 only joins the components.
- **New stages.**
  - `S02T_trajectory` (`.venv-lingbot`, GPU) right after the audit: one LingBot pose per audited frame. Keyframe interval 8, then 16 on CUDA OOM. The allocator cap is 14 GiB minus the measured CUDA context, so the runner limits (14 GiB GPU, 6 GiB RSS) stay unchanged. PyTorch's idle compile workers are switched off and the depth head is dropped (bit-identical poses), so host RSS stays near 3.6 GiB for 381 frames.
  - `S06H_place` (`.venv-geometry`): Sim3 placement on the LingBot path, ICP + pose graph, demotion of the worst-junction group.
  - `S06H_bridges` (`.venv-inference`): DA3 depth for unplaced frames on carried poses; DA3 is not loaded when every frame was placed.
  - `S06H_fuse` (`.venv-geometry`): ownership fusion + GPU TSDF into one component `world` with a fusion report and an overview render.
  - A mesh that needs more than 262,144 TSDF blocks gets voxels a quarter larger until it fits: above that Open3D 0.19 crashes while extracting it. The GPU grid is allocated at full size, so it no longer runs out of memory while growing, and a frame whose pixels are all owned by others is skipped instead of aborting the mesh. Applies to S06 and S06H_fuse.
  - `S07` predicts the HTML size and rescales the viewer divisor so the tour fills, but stays under, 100 MB; a refinement preset divisor only shrinks.
- **The job stops with a reason instead of delivering separate areas.** Video too long for one LingBot path, cameras that do not fit the path, areas that cannot be joined without stacked layers, or no valid camera area. Each reason points to the capture report; the dashboard shows the reason with a link "Unduh laporan Kualitas Rekaman".
- **Delivery** holds only the fused world: `mesh/world.glb`, `denah/world.*`, `reports/hybrid-fusion.json`; an HTML over 100 MB is refused. The review packet lists component `world`, puts the fused render first and carries the fusion QA numbers (path breaks, low-detail frames, unverified share, stacking, floaters p90, demoted groups).
- **Refinement reuse.** An S06 refinement reuses S02T, placement and bridges and reruns only the fusion and the tour; an S07 refinement reruns only the tour. The `viewer_detail` preset is removed: the baseline tour already fills the HTML budget, so only `viewer_light` remains.
- **Removed.** S06G global alignment, the continuity step (S03C camera merge, S03L loop check, `awaiting_loop_check`, the `loop-check` CLI and the dashboard loop-check card) and the experiment scripts (`scripts/scaffold_*.py` except `scaffold_compare.py`, `scripts/lingbot_pilot.py`). Jobs or profiles that still set `global_alignment` or `continuity.enabled` are refused with "Jalankan ulang sebagai job baru."; existing deliveries keep working.
- **Misplaced gap fix.** Frames between two placed areas are carried along the LingBot path from the placed frame on each side. A single LingBot pose turned 88° at such a frame moved 98 s of the long video by up to 13 units. Each side now falls back to its nearest frame where LingBot turns as COLMAP does, when that makes both sides agree better. Bridge poses of the lantai2, lantai3 and workshop runs are unchanged.
- **Camera defaults.** S03 now finds points on plain or soft images (SIFT contrast threshold 0.002, 8,192 points), links places the recording comes back to (loop detection with the local vocabulary tree, quadratic overlap), measures the intrinsics in a first reconstruction and freezes them, and adds video frames where neighbouring keyframes match weakly. These helper frames take part in tracking only and are never exported. Components under 10 frames are dropped. On the long video 571 of 654 frames are in one world instead of 92; workshop, lantai3 and lantai2 are complete (167, 306 and 381 frames). Jobs registered earlier keep their settings.
- **Impossible camera jumps.** S03 drops frames the camera would have to race to. False matches tied 41 lantai2 frames to the rest at ten times their size, with small residuals and no warning. The check flags exactly these and none in 28 other components.
- **False ICP loops.** Placement keeps its loop edges only when they gain more revisit agreement than they cost along the walk. On the long video two loops turned the last 25 s by up to 14.6°.
- **Depth scale.** DA3 takes its scale from the camera motion in a window, which fails where the camera hardly moves (0.24 to 30 times off in single frames). S05 now scales each frame to the COLMAP points it sees. Its effect on noise is mixed on the long video and is not yet checked on the others.
- **Unreliable depth.** S06 uses no pixel of a frame whose depth agrees with its neighbours less than half as often as usual.
- **Memory.** Mesh statistics need 84 instead of 255 bytes per triangle, and the fusion no longer builds a comparison mesh that nothing read.
- **Dashboard fix.** The snapshot takes the audit run from `S02_` stages only, so `S02T_trajectory` no longer hides the capture report.
- **Pre-merge cleanup (2026-12-15).** Removed tooling the pipeline no longer calls, whose input runs were deleted on 2026-12-02:
  - the October pilot scripts, `preflight.py` and `camera_continuity_metrics.py`, with their modules (`camera_metrics`, `legacy`, `localization`) and tests;
  - `lingbot2_infer.py` (LingBot-Map v2, closed) and the unused `depth_scale` module;
  - `pipeline.dense.yaml`, which had none of the new camera defaults, and the l2bp3 pilot configs;
  - the archive docs and `DEVELOPMENT.md`, and the root redirect stubs `PRD.md`, `PROGRESS.md`, `ROADMAP.md`.

  `smoke_da3.py` and `run_depth_pilot.py` stay because S05 and S06H_bridges import their resource guards. `audit_video.py --capture`, `build_full_surface.py --annotations` and `export_room_tour.py --config` are now required, since their old defaults pointed at deleted files; the pipeline always passes them. `archive_outputs.py` asks for `--manifest` / `--archive` instead of defaulting to the deleted archive. The docs now describe the Hybrid stage order, GPU TSDF, the current camera and depth behaviour, the measured runtimes and the Secure Boot driver note (SETUP).
- Tests: 543 Python on the laptop (36 skipped: Open3D/SciPy/trimesh run on the server; the same suite on the server fails only where it failed before the cleanup, through import-order and missing-git effects of one-process runs). Node dashboard/tour tests pass. Server validation delivered one world for every video ([PROGRESS](docs/PROGRESS.md)). User review 2026-12-15: `hyb2-workshop`, `hyb2-lantai3` and `hyb3-lantai2` are fine.

### LingBot scaffold: one world per video (experiment, branch `exp/lingbot-scaffold`) — 2026-12-04

- **Scaffold experiment** (not yet a pipeline stage). `scripts/scaffold_*.py` turns a finished DA3-only job into one world:
  - LingBot-Map v1 gives every sampled frame a pose;
  - COLMAP components are placed by Sim3 and refined with ICP and a pose graph;
  - components that share validated cameras move as one rigid group;
  - frames COLMAP missed get DA3 depth on a carried pose (bridges);
  - fusion keeps one owner per area, so revisits do not stack;
  - the tour HTML stays under 100 MB.
- **Never separate.** A component that fails placement no longer appears as a separate area.
  - Its frames are carried by the LingBot path as bridges.
  - When the run-level junction gate fails, the group with the worst junctions is demoted to bridges, instead of the whole job failing.
  - Bridge runs are carried from the nearest trusted frames on both sides: placed frames and ICP-accepted bridges.
  - Bridge depth with too little overlap to verify fills only space no kept surface covers, and is reported as unverified.
- **Path check.** Every camera step is compared with the job's own fastest COLMAP motion. Breaks are written to the fusion report and named in the tour limitations; the tour is still delivered.
- **Low detail (2026-12-07).** One shared rule marks a frame as low detail when its sharpness is below 0.5 × the median of the frames COLMAP registered in the same video.
  - The capture report blames confirmed gaps of such frames on "Blur / minim detail" and gives texture guidance. Before, they showed as "unknown" with "fixable during processing".
  - Fusion keeps only the pose of a bridge that is unregistered, low detail and not ICP-verified. The tour names those time ranges ("hanya jalur, tanpa geometri").
- **Rigid demoted groups (2026-12-07).** A COLMAP group that fails placement keeps its own shape.
  - It moves as one rigid body: a trimmed Sim3 from its camera centres to the placed or carried poses of its frames. It is no longer carried frame by frame.
  - The tour lists path breaks as merged frame ranges, at most 10, longest first.
- **Review fixes (2026-12-07).**
  - A demoted group whose camera centres are collinear (a straight walk) falls back to per-frame carrying instead of stopping the bridge stage and fusion.
  - A bridge with no ICP correspondences is never accepted, even when the placed frames have none either.
  - The v2 adapter refuses a stream that returns more poses than frames instead of shifting frame names.
- **LingBot-Map v2 pilot, closed 2026-12-07** (`scripts/lingbot2_infer.py`, `.venv-lingbot2`, CC BY-NC; internal non-commercial use accepted).
  - Memory stays flat at 11.53 GiB up to 654 frames, or 12.69 GiB with depth (`--depth`).
  - Camera positions are 2–7× less accurate than v1 on our portrait footage, and worse again with rotated input.
  - v2 alone (its own poses and depth, no COLMAP or DA3) gives rough, noisy meshes. Its depth agrees within 5% on 69.5% of pixels between neighbouring frames, against 96.7% for DA3 with COLMAP poses.
  - The survey-site recipe stays COLMAP + DA3, with LingBot v1 only to join components. v2 is not used.
- **Host RAM guard.**
  - Experiment scripts (`lingbot_pilot.py`, `lingbot2_infer.py`, `scaffold_place_refine.py`, `scaffold_bridge_depth.py`, `scaffold_fuse.py`) start the same host RAM watchdog as pipeline stages: they refuse to start below 8 GiB free and exit below 2 GiB.
  - The LingBot TSDF runs on the GPU under the GPU lock.
  - Added after a CPU TSDF over 654 frames most likely exhausted host RAM and the shared server had to be rebooted.
- **Validation:**
  - 592 laptop tests;
  - server scaffold modules;
  - reruns on workshop, lantai3 and lantai2, all one world (numbers in `docs/PROGRESS.md`).
- **Limitations:**
  - Where the LingBot path itself jumps and nothing overlaps (lantai2 frames 376–381), the path break is flagged, not corrected.
  - lantai2 frames 295–310 still show a doubled wall.
  - Videos longer than about 670 frames do not fit v1 at interval 16 within 14 GiB.
  - The 654-frame long video (`lantai3-videopanjang-v3`) is still not usable. About 75 s of its 250 s is low-detail footage, so COLMAP splits it into 10 components that no model joins reliably. It needs a new recording.

### GPU surface quality — 2026-12-01

- **S05 resolution is configurable.** DA3 reads `processing.depth_resolution`, which was previously hard-coded to 504. S06 reads the depth run's own resolution back. The default is now 756.
  - Measured on `lantai3-pt1-loop2`: neighbouring-frame agreement 0.45% versus 0.57%, and 10-frame agreement 85% versus 60% of pixels within 5%.
  - Peak GPU memory 11.6 GiB, inside the 14 GiB budget.
- **S06 runs on the GPU.**
  - The multi-view evidence uses torch CUDA, with 8 time neighbours (`processing.multiview_neighbors`).
  - The fixed 12% tolerance is replaced by a tolerance per frame pair: 3 × 1.4826 × MAD of the pair's own relative residuals. On `loop2` the median tolerance is 3.5% at 504 and 2.8% at 756.
  - TSDF uses Open3D `VoxelBlockGrid` on CUDA. The CPU path stays as the fallback.
  - The default voxel divisor is 120, the finest that fits the host and GPU guards: 11.8 M triangles, 6.0 GiB GPU, 5.4 GiB host RSS. Divisor 160 crashed inside Open3D CUDA.
- **Mesh topology statistics** are computed with NumPy and SciPy instead of Open3D edge maps, which exceeded the 6 GiB host budget on fine meshes.
- **S06 logs host RSS per phase.**
- **`depth_consistency.py`** reports multi-view depth agreement.
- **Loop-check decisions** bind to the SHA of the pair evidence, so a rerun that reproduces identical evidence keeps the user's decision.
  - When a rerun produces different pair evidence (for example, COLMAP rerunning after a server Python update), the job waits for a new loop check in the dashboard. It no longer fails. The older decision is kept as `loop-check-decision.superseded-<sha12>.json`.
- **Fixed: GPU TSDF colours.** One extracted colour slightly above 1.0 rescaled the whole mesh by 1/255, so the v003 and v004 meshes and the top-down maps of `loop2` were nearly black. Colours are now clipped per value.

### Top-down colour map on the denah — 2026-12-01

- S07 now writes `<component>-topdown.png` for every component, including the combined `architecture` group. It is a colour view from above of the source mesh below a ceiling cut at the top section height (floor + 1.55 × median camera height), so the cut adapts to each capture. The highest surface wins each pixel; only single-pixel splat gaps are filled and unseen areas stay transparent.
- The image uses the same pixel mapping as the denah evidence image. The HTML Denah tab shows it under the wall lines and the camera path, with a **Peta warna** toggle (on by default; disabled for older bundles). Deliveries copy it to `denah/<component>-topdown.png`.
- CPU only; no change to cameras, depth or TSDF. Existing jobs get the map with `run_pipeline.py repackage --job-id JOB --rebuild`: the server worker restarts, reuses every unchanged stage, recomputes the stages whose code changed (here S06G and S07) and writes a new delivery version. It refuses a compacted job, because depth would recompute on GPU.

### Storage compaction for finished jobs — 2026-12-01

- `run_pipeline.py compact --job-id JOB [--dry-run]` and the dashboard button **Ringkas storage** free server space on a completed, delivered job. The user picks the job; nothing runs automatically.
- In the latest passed attempt of each stage it removes the depth window predictions (`S05_depth_*/window_*/`) and every PLY mesh that has a same-stem GLB (`S06_surface_*`). Identical files across attempts are hardlinked after a fresh SHA-256 check. S03 undistorted images, final per-frame depth, GLB meshes, renders, reports, failed attempts and everything local stay.
- The job's server `worker.lock` is held during the change. `outputs/jobs/JOB/compaction/compaction-NNN.json` records every removed path with its size and SHA-256, the hardlinked groups and the bytes freed; a copy is kept in the local job folder and the dashboard shows `Diringkas: −X GB`.
- A later resume or refinement recomputes the compacted S05/S06 attempts automatically (S05 on GPU), because stage reuse requires every recorded artifact. The dashboard dry run lists the bytes per class before the user confirms.
- The code is synced to the server before each compaction, and `.sync-files` lists the new module.

### Adaptive camera-model merge — 2026-11-30

- `--merge-shared-models` no longer fits Sim(3) on shared camera centres. It pairs the 3D points that shared keypoints see in both models, seeds the fit with least-median-of-squares, then refits on 3-sigma MAD inliers. Shared frames on a straight path no longer block a merge.
- The gate holds out every third correspondence and projects it into the shared target images. A model is absorbed when the median aligned error is at most the p95 of the target model's own error on the same observations. The fixed limits (6 shared frames, 2 % centre, 3° orientation) are removed, and centre/orientation residuals are reported as diagnostics only.
- After global BA the merged mean observation error must stay within the merged inputs' pooled mean + one standard deviation, replacing the fixed 1.5×.
- `S03_continuity` falls back to the baseline cameras, without a loop check, when two of its accepted areas still share frames (`continuity_overlap_unmerged`), because S06G would stack their meshes. Disjoint areas still go to the loop check.

### Continuity run and manual loop check — 2026-11-30

- A job whose baseline camera run has more than one accepted area runs one CPU continuity camera attempt (`S03_continuity`, seeded E3 flags) and a loop-pair evidence stage (`S03L_loop_pairs`: up to 8 pairs at least 20 s apart that join different baseline areas, plus the coverage difference). Enabled by `processing.continuity` in `configs/pipeline.yaml`.
- When new links exist, the worker stops before depth with `awaiting_loop_check`. The controller fetches the pair list and thumbnails into `qa/loop-check/`. The dashboard shows a **Cek loop** card with `Setujui, lanjut depth` / `Tolak, pakai baseline`, a `(!)` tab-title marker and an opt-in desktop notification. `run_pipeline.py loop-check --decision approved|rejected` records the same decision from the CLI.
- The decision is written once, bound to the pairs run and its SHA, and synced on resume; cached stages replay. A failed continuity attempt or no new links continues with the baseline cameras. Single-area, legacy and camera-reuse jobs are unchanged.
- The controller ignores the pre-restart worker status for up to 120 s after starting a worker, so a resume no longer reads its own stale `failed`/`awaiting` state.

### Demo video from finished jobs — 2026-11-30

- `scripts/render_demo.py` renders a 1920×1080, 30 fps H.264 MP4 (no audio) from finished jobs listed in `outputs/demo/config.yaml` (template `configs/demo-video.example.yaml`). Nothing is recomputed.
- The composition page `web/demo/` (Three.js 0.186.1, esbuild) draws every frame from `seek(frame)`: intro line, steps 01/02, a stage replay labelled `Replay dari job selesai`, delivered outputs, and a split view of the source video next to the mesh rendered from the recorded camera poses. Frames are captured with the pinned Playwright CLI; ffmpeg overlays the source video.
- Numbers come from recorded files only. Missing stage durations are not shown; camera gaps over 2 s hold the last pose with `Tidak terekonstruksi`. The source video is checked against the job's SHA-256, and the MP4 is created exclusively under git-ignored `outputs/demo/`.

### Dashboard LAN access — 2026-11-27

- `scripts/start_app.sh --lan` (or `serve_dashboard.py --lan`) also serves the dashboard on the machine's LAN address, opened directly at `http://<LAN-IP>:<port>` with no login. Anyone on the same network can view interiors and start jobs; the terminal prints this warning at start. The Host allowlist adds only the detected LAN address, and mutations still need the same-origin session token. The default stays loopback-only.

### Camera model merge (E3) — 2026-11-26

- `scripts/reconstruct_full_cameras.py --merge-shared-models` merges camera models that share at least 6 registered frames into the largest model, using a Sim(3) fitted on the shared camera centres. It applies the same gate as S06G: conditioned centres, a positive scale, centre residual at most 0.02 × the shared trajectory extent, and orientation within 3°. A rejected model keeps its own coordinates. The attempt fails if the error after BA exceeds 1.5× the worst input model. It then re-triangulates from the database and runs one global bundle adjustment, with intrinsics frozen when they are fixed.
- Depth and TSDF are then built once for the linked span, instead of S06G concatenating offset meshes that overlap.
- Models outside the root's linked group stay separate. The run report records `model_merge`.

### Recording-timeline tour — 2026-11-25

- The room tour plays every component in recording order. A timeline strip shows verified segments and labelled gaps, and a gap card fades to the next component with no camera interpolation (spec D6, without predicted segments).
- `run_pipeline.py repackage --job-id JOB` builds a new delivery version with the current viewer from the stored review bundle. It runs only for a completed job whose review is still pending.
- `repackage` re-verifies the stored bundle hashes and refuses jobs in a refinement round.
- `lantai3-videopanjang-v3` deliveries `v002` and `v003` use the new tour; `v003` carries the final-review fixes. Browser QA passed; `v001` is unchanged.

### Long-sequence job v3 — 2026-11-25

- `lantai3-videopanjang-v3` runs depth, TSDF and the tour from the E1 cameras. It has 10 components and no failures, but S06G finds no validated alignment, so the components stay separate. Review is pending.

### Camera continuity experiment E2 — 2026-11-24

- `--seed-features-only` (requires `--seed-database-run`) keeps only the seed features. It clears the copied matches and two-view geometries, and runs the CLI matching with the frozen-intrinsics prior. `--quadratic-overlap` replaces the hard-coded `False`.
- Seeded runs without `--seed-features-only` record `matching_policy.mode: seeded` with the seed's policy, and refuse new matching options.
- E2 on `lantai3-videopanjang` (loop detection, quadratic overlap):
  - Accepted worlds drop from 10 (E1) to 6.
  - The largest world joins five separate time runs between 3 and 246 s.
  - These loop links have not been validated, because a false loop closure has not been ruled out.
  - E2 is not used for depth until the frame pairs are checked manually.

### Camera continuity experiment E1 — 2026-11-24

- `scripts/reconstruct_full_cameras.py` gains opt-in flags for a new immutable CPU attempt:
  - `--seed-database-run` copies the `database.db` of a finished S03 run read-only, then skips extraction and matching.
  - `--fixed-intrinsics-from component_NNN` writes that component's calibration into the copy as a prior, clears the two-view geometries, re-verifies them, and maps with intrinsics refinement off.
  - `--min-model-size` replaces the fixed value 3.
  - Without these flags, behaviour is unchanged. The run's report and manifest record the settings in `camera_policy`.
- `scripts/camera_continuity_metrics.py` compares two full camera runs and prints JSON:
  - number of worlds and registered frames
  - largest world span
  - residuals
  - maximum speed spike relative to the median
  - which listed splits a candidate world closes; a shared boundary frame alone does not count
- E1 on `lantai3-videopanjang`:
  - 17 accepted worlds became 10, mostly because fragments of 3–4 frames were dropped.
  - The speed spike fell from 9.10× to 1.50× the median.
  - Accepted frames went from 466 to 460.
  - 0 of 4 soft splits closed.
  - The seed database is unchanged.

### Capture quality report — 2026-11-24

- Added a "Kualitas Rekaman" section to the dashboard Progress tab for the person who recorded the video. It shows a usable-frame score, a timeline of problem segments, a list sorted with re-record items first, and click-to-seek in the source video.
- The report starts as "at risk / unconfirmed" from the S02 audit metrics, then becomes "confirmed" after S03 using the frames that cameras did not register. Reasons (blur, too dark, too bright, moving too fast, unknown cause) are proxies. Glass, reflections and moving objects are not detected.
- The report is descriptive only. It never drops frames or changes sampling. Only confirmed gaps of at least 1 s with a measured primary reason are listed for re-recording.
- "Unduh laporan (HTML)" exports one offline file with inline thumbnails and no external URL. The report JSON is also kept at `outputs/jobs/JOB/qa/capture-quality.json`.
- `src/room_reconstruction/capture_quality.py` is part of the remote sync manifest, because the progress snapshot runs on the server.

### Manual review UI — 2026-10-29

- Added a simple global review session to the dashboard Hasil akhir tab with local evidence links and Accept, Need review, or Reject/perlu rekaman ulang choices.
- Reject requires a reason and maps to `needs_capture`; Accept with known gaps maps to `accepted_partial`. The existing JSON/CLI flow remains available for detailed review and refinement.

### Fixed — 2026-10-28

- Added a regression check for the remote sync manifest and included `src/room_reconstruction/scope.py`. Remote workers now receive the scope module required by `pipeline_steps.py`.
- S02 audit contact sheets now recover a missing review thumbnail from its extracted keyframe, while still failing when both evidence images are unavailable.

### Single-room scope — 2026-10-28

- Added normalized job scope metadata for `full_traversal`, `single_room`, and `connected_area`, with optional time bounds and source-frame provenance.
- Dashboard and delivery reports can label a single-room/connected-area reconstruction without changing DA3, TSDF, resource guards or manual review semantics. `full_room_reconstruction_complete` remains false until an independent review decision.
- Added `configs/pipeline.single-room.yaml` for the `workshop.MOV` pilot. LingBot-Map is not installed or invoked; only bounded-scope orchestration concepts are represented.

### Pantry–IT camera refinement checkpoint — 2026-10-26

- A private CPU-only calibrated-cache experiment on `lantai2_part4.MOV` retained 553/555 audited observations in one camera world, including every audited pantry/corridor/IT observation. Native temporal discontinuities around 20, 62 and 97.8 seconds were corrected: the largest speed-to-median diagnostic fell from 407.72 to 1.44 across the full trajectory, without smoothing poses or changing mapper/triangulation thresholds.
- Shared triangulated tracks at the four inspected transitions increased from 0/0/12/12 to 822/137/809/779. The refined model passed the existing calibration/residual gates and all 553 undistorted frames passed the inference input contract. This is camera consistency evidence, not metric or mesh-quality acceptance.
- Job `lantai2_part4_calib_1026` reuses that take's audit and corrected cameras. At the recorded checkpoint it is `waiting_resources` before inference; no depth, mesh, floorplan or HTML product for this take has been produced.
- Refinement scripts/evidence remain private experiments; the default pipeline has not gained automatic calibrated re-verification. Original attempts/products and baseline feature/match data remain unchanged. See [progress](docs/PROGRESS.md) and [priorities](docs/ROADMAP.md).

### Global architecture alignment — 2026-10-26

- Added conservative camera-world similarity fitting and a deterministic alignment graph. Six shared cameras are required, with disjoint fit/validation cameras, position/orientation gates and cycle checks. Unsupported worlds remain separate; alignment does not validate metric scale or fill missing surfaces.
- Added CPU-only S06G, checksummed input/output artifacts, viewer-transform compensation and optional `mesh/architecture.glb`. Compatible global candidates are included in the HTML/floorplan export while original component worlds remain available.
- `no_alignment` is a successful diagnostic outcome with a transferred evidence report and no dummy global mesh. The real reused lantai3_part2 delivery has 17 worlds without shared frame IDs: it remains unaligned, pending review and incomplete. No new depth inference was used in this validation.
- Restored the exact original annotation SHA for the previous adaptive main surface after diagnosing a duplicate-worker overwrite; overwritten bytes were backed up. Final meshes/products were not rewritten.
- Verification: 280 Python tests (277 passed, 3 backend-dependent skips) with real GLB fixtures using the pinned Trimesh 5.1.1 in temporary test dependencies; 7 JavaScript calibration tests passed. The actual no-alignment delivery passed offline/mobile browser QA; this does not establish reconstruction quality.
- Added an optional dense CLI profile (4 FPS, overlap 64, SIFT 1600/8192). A CPU-only same-video benchmark registered 824/999 cameras versus 370/502 baseline, reduced accepted worlds from 18 to 16 and increased largest-world share from 15.7% to 28.7%. Surface quality remains a separate review; this profile does not fabricate frames or relax resource guards.
- If the requested root is isolated, S06G can select the largest independently validated connected group and retain the original root as fallback. The tour groups merged worlds into one entry without dropping fallback views; original local meshes remain separate downloadable artifacts.
- Real connected-group validation completed: 824/999 processed frames, two worlds merged using 20 shared cameras (6 held out), 10 fallback worlds, all 824 viewpoint IDs preserved and all 12 local meshes byte-identical to the prior candidate. Architecture GLB/floorplan/HTML and offline/mobile QA passed. Quality remains pending/unassessed: floating/stretched surfaces and holes persist, and the whole building is not connected.
- Final connected-group regression: 282 Python tests (279 passed, 3 backend-dependent skips), plus 12 alignment/GLB tests in the pinned server geometry runtime. Initial 7 JavaScript calibration tests and positive synthetic HTML QA also passed.

### Changed

- The default room-tour profile now samples original video frames adaptively: base 2 FPS and up to 4 FPS in high-motion intervals, with sequential camera matching at overlap 32. Loop closure is optional and requires a local vocabulary tree for offline execution.
- Audit reports persist motion metrics and sampling settings so higher-density frame selection remains traceable and bounded.
- The default motion threshold is calibrated to the recorded iPhone profile at 0.03; it remains configurable per job because motion scores depend on resolution and scene content.

### Fixed

- DA3 smoke/full-depth resource isolation now accepts the configured GPU by UUID regardless of its host index. The selected device remains the only visible CUDA device and is addressed as logical `cuda:0`.
- Added regression coverage for a selected physical GPU at index 1.

## [0.1.0] — 2026-10-19

First source checkpoint of ArchiCon. The working reconstruction/dashboard/viewer implementation was validated during 14–16 October 2026; this checkpoint adds repository guidance and publication hygiene.

### Added

- Video-to-room pipeline: orientation/PTS audit, keyframe selection, CPU SfM cameras, pose-conditioned DA3-LARGE depth, masks/filtering, CPU TSDF, mesh/render and draft floorplan export.
- End-to-end orchestration with detached worker/controller, resource gates, checksums, resume, immutable attempts and versioned delivery.
- ArchiCon local dark dashboard for input/upload, actual progress/logs/previews, result viewing and ZIP download.
- Offline architecture/interior room tour with embedded Plex/fonts/assets, component thumbnails, orbit, roof clipping, recorded-camera playback/gap stops, 2D evidence and draft calibration JSON/SVG.
- Manual review packet/schema and bounded S06/S07 refinement; no automatic review-service invocation.
- Reversible cold archival with SHA inventories, no-overwrite renames, lock checks, journal and restore.
- AGENTS.md repository rules, safe machine-profile examples and setup documentation. Private profiles, runtime/data/model files and working plans are excluded from Git.

### Verified baseline

- Fresh full-video, smoke, nested-layout and HTTP packaging paths have recorded local/server evidence.
- The independent room recording completed; the user reported overall OK. Its private v002 delivery aligns the viewer with ArchiCon; mesh/floorplan/camera data are identical to v001, with quality review still pending/unassessed.
- Prior viewer regression: 258 Python tests (254 passed, 4 environment-dependent skips), 7 JavaScript calibration tests and 65 server pipeline tests. Offline QA covered all 4 components, 252 unique recorded views, 320–1440 px layouts, playback/gap/lookaround, JSON/SVG, HTTP/CSP, dashboard iframe and ZIP.
- Checkpoint regression: 258 Python tests in the workspace (254 passed, 4 backend-dependent skips) and in a clean staged-source export (253 passed, 5 skips, including one unavailable private audit fixture). Both runs passed all 7 JavaScript calibration tests. The clean export reused the existing Python environment; it was not a fresh dependency installation.
- Frozen offline `npm ci --prefix web` succeeded from the clean export root without changing the lockfile. Publication checks cover 150 source/documentation files and exclude private profiles, secrets, media, reconstruction products, model weights and local plans.

### Known limitations

- Dimensions are relative until a measured reference is calibrated and independently checked. Floorplans are geometry slices, not semantic architectural drawings or survey measurements.
- Frame coverage does not prove complete room/surface coverage. Holes, glass/dynamic-object errors and separate unaligned component worlds remain possible.
- Review is manual; completed computation is not quality acceptance. Unobserved geometry requires better capture rather than invented surfaces.
- MapAnything, optimized Gaussian Splatting, generic camera recovery/submap alignment and CAD export are not implemented.
- The full pipeline requires a configured server, local DA3/vendor/model cache and separate audit/inference/geometry runtimes. Runtime setup is documented but not a hermetic one-command deployment.
- Final HTML, videos, meshes and historical job evidence remain on the configured devices/server; cloning this repository does not retrieve them. Cold experiments must be restored before historical resume/reuse.
