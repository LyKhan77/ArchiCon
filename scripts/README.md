# Entrypoint pengguna

Gunakan `run_pipeline.py run --input VIDEO --job-id ID` dari root proyek. Job baru: `outputs/jobs/ID/`; hasil final: `end_product/ID/vNNN/`. Subcommand lain menerima `--job-id`: `plan`, `status`, `resume`, `prepare-review`, `apply-review --review-file FILE`, `repackage [--rebuild]` (paket vNNN baru; `--rebuild` menjalankan ulang stage yang berubah) dan `compact [--dry-run]`. Review manual saja. Lihat [README](../README.md) dan [WORKFLOW](../WORKFLOW.md).

Stage CLI di bawah dijalankan oleh orchestrator, yang juga mengelola resource gate, transfer, checksum dan QA. Jalankan manual hanya untuk diagnosis, dengan run ID baru.

# Stage pipeline

Runtime server per stage ditentukan `pipeline_steps.stage_command`.

| Stage | Entrypoint | Runtime | Kontrak |
|---|---|---|---|
| S02_audit | `audit_video.py --capture FILE --run-id NAME` | `.venv` | Decoder PTS, rotasi, sharpness/exposure, keyframe uniform/adaptive, contact sheet |
| S02T_trajectory | `run_hybrid_trajectory.py --audit-run AUDIT --config MACHINE --run-id NAME` | `.venv-lingbot` | Lintasan LingBot-Map v1 untuk semua frame audit; interval keyframe 8, lalu 16 saat OOM; lewat 16 berhenti `trajectory_too_long` |
| S03_camera | `reconstruct_full_cameras.py --audit-run AUDIT --run-id NAME` | `.venv` | PyCOLMAP CPU; semua frame audit; komponen terpisah dan frame tanpa kamera dicatat |
| S05_depth | `run_full_depth.py --camera-component PATH --run-id NAME` | `.venv-inference` | DA3-LARGE per window (≤16 view, stride 12); skala depth per frame dari titik COLMAP yang terlihat |
| S06_surface | `build_full_surface.py --depth-run DEPTH --camera-component PATH --annotations FILE --run-id NAME` | `.venv-geometry` | Mask orang, filter spasial/multi-view, frame dengan depth tidak andal dibuang, TSDF GPU |
| S06R_render | `render_full_surface.py --surface-run SURFACE --run-id NAME` | `.venv-geometry` | Render per frame, MP4 2 fps, overview, GLB tampilan |
| S06H_place | `run_hybrid_place.py --config hybrid-place.json --run-id NAME` | `.venv-geometry` | Komponen COLMAP ditempatkan pada lintasan LingBot, ICP + pose graph; berhenti `root_fit_failed` / `placement_inconsistent` |
| S06H_bridges | `run_hybrid_bridges.py --config hybrid-bridges.json --run-id NAME` | `.venv-inference` | Depth DA3 untuk frame bridge; tanpa bridge DA3 tidak dimuat |
| S06H_fuse | `run_hybrid_fuse.py --config hybrid-fuse.json --run-id NAME` | `.venv-geometry` | Fusi kepemilikan + TSDF GPU menjadi satu dunia (`world.glb`, kamera, render manifest, `overview.png`) |
| S07_tour | `export_room_tour.py --config FILE --run-id NAME` | `.venv-geometry` | Verifikasi SHA mesh/kamera, denah (irisan, SVG/PNG), mesh viewer, `tour-data.json` |

Opsi kamera yang dipakai pipeline berasal dari `processing` di [pipeline.yaml](../configs/pipeline.yaml):
- Matching: `--matching sequential --overlap 32 --loop-detection --vocab-tree-path PATH --quadratic-overlap`.
- Fitur: `--max-features 8192 --peak-threshold 0.002`.
- Kalibrasi dan tracking: `--calibrate --helper-fps 10 --min-model-size 10`.

Frame yang kecepatan kameranya mustahil dibuang (`camera_jumps.py`).

`node web/build.mjs --data PATH/tour-data.json --output PATH/room-tour.html` membangun satu HTML offline dengan GLB/PNG/JS/CSS tertanam (exclusive-create).

Setiap run memakai ID baru. `status.json` menentukan selesai/gagal; keberadaan artefak saja tidak cukup. Meter memerlukan acuan kalibrasi.

# Helper dan alat

| File | Fungsi |
|---|---|
| `pipeline_worker.py`, `dashboard_controller.py` | Worker job terlepas dan controller dashboard; dipanggil `run_pipeline.py` dan dashboard |
| `serve_dashboard.py`, `start_app.sh` | Dashboard lokal (`--lan` untuk akses LAN dengan link akses) |
| `smoke_da3.py`, `run_depth_pilot.py` | Guard resource GPU dan budget depth yang di-import S05 dan S06H_bridges; CLI pilotnya tidak dipakai lagi |
| `fuse_tsdf.py` | Guard CPU/RSS, ekspor mesh dan verifikasi hash yang di-import S06 |
| `archive_outputs.py prepare\|apply\|verify\|restore` | Arsip dingin terverifikasi SHA, tanpa fungsi hapus; `verify`/`restore` memerlukan `--manifest` |
| `scaffold_compare.py` | Perbandingan numerik tour eksperimen scaffold; `topdown_numbers` dipakai untuk mengukur peta top-down |
| `render_demo.py` | Video demo MP4 dari job selesai (lokal, tanpa komputasi ulang) |
