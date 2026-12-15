# Tech stack — ArchiCon

**Diperbarui:** 15 Desember 2026. Dokumen ini menjelaskan stack yang benar-benar dipakai oleh implementasi. Versi di bawah adalah pin proyek atau runtime yang terpasang (dicek di laptop dan server pada tanggal ini), bukan klaim versi terbaru upstream.

## 1. Arsitektur

```mermaid
flowchart TD
    A[Browser: ArchiCon HTML/CSS/JavaScript] --> B[Backend lokal Python: HTTP API]
    B --> C[Controller detached di laptop]
    C -->|SSH + rsync| D[Worker dan StageRunner di server]
    D --> E[Audit video: FFmpeg, OpenCV]
    E --> T[Lintasan: LingBot-Map v1, satu GPU]
    T --> F[Kamera: PyCOLMAP CPU]
    F --> G[Depth: DA3-LARGE + PyTorch, satu GPU]
    G --> H[Mask, filtering, TSDF: Open3D GPU]
    H --> S[Satu dunia: penempatan, bridge, fusi]
    S --> I[Render, mesh viewer, denah]
    I -->|Bundle dengan checksum| C
    C --> J[esbuild + Three.js: HTML offline]
    J --> K[Browser QA dan paket end_product]
    K --> L[Review manual dan kalibrasi]
    B -. Snapshot status dan preview .-> D
```

Dashboard memerlukan backend lokal yang aktif. **Room tour hasil ekspor** adalah satu HTML mandiri yang dapat dibuka tanpa backend atau internet. Keduanya produk berbeda.

## 2. Stack per lapisan

| Lapisan | Teknologi aktual | Peran / sumber implementasi |
|---|---|---|
| Dashboard | HTML, CSS, JavaScript biasa; Fetch/XHR; IBM Plex Sans lokal | Input/upload, history, progress dan hasil; [web/dashboard](../web/dashboard/) |
| Desain dashboard | Adaptasi Carbon Gray100 dari [DESIGN.md](../DESIGN.md) | Dark mode, sudut siku, garis tipis, aksen biru; CSS sendiri, tidak memasang package Carbon |
| Backend web | Python 3.12 stdlib `ThreadingHTTPServer` | HTTP localhost, upload/file streaming, byte range video, ZIP, Host/origin/token; [dashboard_http.py](../src/room_reconstruction/dashboard_http.py), [dashboard_service.py](../src/room_reconstruction/dashboard_service.py) |
| Orchestration | Python 3.12, PyYAML, subprocess, JSON, SHA-256, `fcntl.flock` | Registrasi, controller/worker detached, resume, pengunci, attempt immutable dan provenance; [pipeline_cli.py](../src/room_reconstruction/pipeline_cli.py), [pipeline_state.py](../src/room_reconstruction/pipeline_state.py) |
| Transport | OpenSSH dan rsync | Source allowlist, input video, bundle/artefak terverifikasi; tanpa `--delete` |
| Audit video | FFmpeg/ffprobe, OpenCV, NumPy | Metadata/durasi/PTS/rotasi, sharpness, normalized inter-frame motion, uniform/adaptive keyframe selection dan contact sheet; [ingestion.py](../src/room_reconstruction/ingestion.py) |
| Kamera | PyCOLMAP 4.2.1, CPU SIFT, sequential/exhaustive matching, optional loop closure, incremental SfM/bundle adjustment, undistortion | Pose dan intrinsics per komponen; [reconstruct_full_cameras.py](../scripts/reconstruct_full_cameras.py) |
| Depth | Depth Anything 3 LARGE, PyTorch/CUDA, NumPy float32 | Inference per window dengan kamera terverifikasi; [run_full_depth.py](../scripts/run_full_depth.py), [full_take.py](../src/room_reconstruction/full_take.py) |
| Lintasan + satu dunia (Hybrid) | LingBot-Map V1 (`lingbot-map-long.pt`), PyTorch/CUDA, SDPA; Open3D CUDA ICP/TSDF | S02T memberi satu lintasan kontinu untuk semua keyframe; S06H menempatkan komponen COLMAP, mengisi frame yang hilang dengan DA3 (bridge) dan memfusi satu mesh. Pose saja dari LingBot; geometri tetap COLMAP + DA3. [hybrid_trajectory.py](../src/room_reconstruction/hybrid_trajectory.py), [hybrid_place.py](../src/room_reconstruction/hybrid_place.py), [hybrid_bridges.py](../src/room_reconstruction/hybrid_bridges.py), [hybrid_fuse.py](../src/room_reconstruction/hybrid_fuse.py), [pipeline_hybrid.py](../src/room_reconstruction/pipeline_hybrid.py) |
| Mask orang | TorchVision SSDLite320 MobileNetV3 Large COCO, CPU | Bounding box orang + anotasi per-frame yang terikat image hash; [build_full_surface.py](../scripts/build_full_surface.py) |
| Filtering | NumPy, OpenCV, modul proyek | Validity/confidence, diskontinuitas depth, mask, occlusion dan multi-view consistency; [filtering.py](../src/room_reconstruction/filtering.py) |
| Mesh | Open3D 0.19.0 `VoxelBlockGrid` CUDA (CPU `ScalableTSDFVolume` hanya fallback), Trimesh 5.1.1 | Integrasi depth, triangle mesh, PLY/GLB dan transform display; [meshing.py](../src/room_reconstruction/meshing.py) |
| Render QA | Triangle raycasting Open3D, NumPy, Pillow, FFmpeg | Perbandingan source/render, overview dan lintasan; [mesh_audit.py](../src/room_reconstruction/mesh_audit.py), [render_full_surface.py](../scripts/render_full_surface.py) |
| Denah | NumPy irisan horizontal, OpenCV raster/Hough, SVG/PNG | Estimasi lantai, bukti tiga irisan dan kandidat garis; [floorplan.py](../src/room_reconstruction/floorplan.py), [export_room_tour.py](../scripts/export_room_tour.py) |
| Room tour | Three.js 0.186.1, GLTFLoader, OrbitControls, WebGL, HTML/CSS/JS | Workspace arsitektur/interior dark mode, navigasi komponen, roof clipping, recorded viewpoints/playback, denah dan kalibrasi; [web/tour](../web/tour/), [panduan](ROOM_TOUR.md) |
| Packaging web | Node.js, npm, esbuild 0.28.2 | Menanam JavaScript, data, CSS, GLB, bukti denah serta font Plex WOFF2/lisensi OFL ke satu HTML; [web/build.mjs](../web/build.mjs) |
| Verifikasi | Python unittest, tes JS (kalibrasi, timeline, demo), Playwright CLI 0.1.22 lewat `npm exec` untuk pipeline QA | Kontrak koordinat/resource/artefak, browser offline/desktop/mobile; [tests](../tests/) dan [web/tour/calibration.test.mjs](../web/tour/calibration.test.mjs) |
| Review | Paket JSON + schema + CLI manual | Tidak memanggil agent/LLM otomatis; [pipeline_review.py](../src/room_reconstruction/pipeline_review.py), [schema review](../schemas/agent-review.schema.json) |

Tidak ada database, message broker, frontend framework atau layanan cloud wajib. Status persisten memakai file JSON/JSONL; polling UI sekitar 4 detik dan snapshot worker sekitar 3 detik. Tidak ada WebSocket atau estimasi persentase komputasi buatan. Persentase upload hanya menghitung byte browser → laptop.

## 3. Runtime dan versi

| Environment | Peran | Pin / versi yang tercatat |
|---|---|---|
| Laptop `.venv` | Dashboard, controller, tes dan packaging | Python 3.12; package dasar PyYAML; audit opsional NumPy/OpenCV |
| Server `.venv` | Audit, kamera dan worker | Python 3.12; PyYAML 6.0.3, NumPy 2.5.4, OpenCV headless 4.14.0.94, PyCOLMAP 4.2.1 CPU |
| Server `.venv-inference` | DA3 | PyTorch 2.11.0+cu130, torchvision 0.26.0, xformers 0.0.35, NumPy 1.26.4; source DA3 vendor lokal |
| Server `.venv-geometry` | Mask, filtering, TSDF, render, S06H_place/fuse dan ekspor | PyTorch 2.11.0+cu130, NumPy 1.26.4, Open3D 0.19.0, Trimesh 5.1.1; TorchVision untuk detektor CPU |
| Server `.venv-lingbot` | LingBot-Map v1, stage S02T pipeline | Python 3.11.15, PyTorch 2.8.0+cu128, NumPy 2.4.6; source vendor `vendor/lingbot-map` commit `0d9b790` |
| Node/npm lokal | Build HTML dan browser QA | Dependency web terikat [package.json](../web/package.json) dan [package-lock.json](../web/package-lock.json) |

Pin langsung: [audit requirements](../environments/audit.requirements.txt), [camera requirements](../environments/camera.requirements.txt), [geometry requirements](../environments/geometry.requirements.txt), [lingbot requirements](../environments/lingbot.requirements.txt). Runtime inference/geometry dibuat dari runtime yang tersedia dan masih memiliki ketergantungan package sistem/user; **bukan environment hermetik dengan lock transitive lengkap**. Detail bootstrap dan batas reproduksi: [environments/README.md](../environments/README.md).

Open3D 0.19 dipertahankan karena fixture TSDF float32 pada eksperimen proyek gagal dengan runtime 0.20 yang diuji. Ini temuan pada runtime tersebut; bukan klaim setiap konfigurasi upstream 0.20 gagal. Runtime CUDA wheel PyTorch berbeda dari compiler CUDA sistem; pipeline mesh saat ini tidak memerlukan build extension Gaussian Splatting.

## 4. Model dan parameter pipeline

- Model aktif: `depth-anything/DA3-LARGE`, revision `c54c26b16ec04d218e8d584ecf4bce082a9fcc20`, bobot lokal `model.safetensors` 1.643.843.860 byte. Registry: [configs/models.yaml](../configs/models.yaml). Source DA3 berasal dari vendor server; run merekam source/API/weights hashes.
- Model lintasan pipeline (registry `lingbot_map_v1`): `robbyant/lingbot-map`, file `lingbot-map-long.pt`, revision `e8984048a940fbdfa19909f8cc0c0ad834c1ee5a`, 4.632.303.465 byte, SHA-256 `832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409`; kode dan bobot berlisensi Apache-2.0. Input `crop` 518×518, mode streaming, attention SDPA, KV window 64. Skala relatif dan intrinsics prediksi; COLMAP tetap sumber pose lokal dan DA3 sumber depth.
- Jalur LingBot-Map v2 ditutup 2026-12-07: pose dan depth kalah dari v1 dan DA3 + COLMAP; tidak dipakai pipeline. Bukti di [PROGRESS](PROGRESS.md).
- Inference memakai `w2c` dan intrinsics dari kamera undistorted, `align_to_input_ext_scale=True`, `infer_gs=False`, referensi `first`, window maksimal 16 view/stride 12, process resolution 756 (`processing.depth_resolution`). Skala depth tiap frame dikoreksi dengan titik COLMAP yang terlihat frame itu. Hasil tetap optical-axis Z-depth dalam unit scene relatif; resolusi output mengikuti rasio gambar dan resize model.
- Sampling default memakai base 2 keyframe/detik dan adaptive 4 keyframe/detik pada interval dengan normalized inter-frame motion di atas threshold 0,03. Semua frame tetap berasal dari video asli; frame sintetis tidak dibuat. Kapasitas frame dihitung dari durasi dan high-motion rate; angka 302 khusus video acuan, bukan konstanta untuk semua rekaman.
- Profil room-tour memakai sequential overlap 32 + quadratic overlap + loop detection (`vocab_tree_path` ke vocabulary tree lokal; pipeline offline tidak mengunduh asset), SIFT maksimal 8.192 titik dengan `peak_threshold` 0,002, komponen minimal 10 frame, kalibrasi intrinsics satu kali (`calibrate`) dan frame bantu 10 fps di antara keyframe yang match-nya lemah (`helper_fps`; tidak diekspor). Matcher `auto` tetap tersedia: exhaustive untuk ≤400 keyframe aktual, sequential di atasnya. Kesuksesan matching/registrasi tetap bergantung pada rekaman; sampling lebih rapat tidak memulihkan frame yang sudah blur.
- Frame yang langkah kameranya mustahil cepat dibuang di S03; frame yang depth-nya bertentangan dengan tetangganya dibuang di S06.
- Default confidence quantile 0,02; voxel length dari median depth/120 (`voxel_divisor`), SDF truncation 8 voxel. Unit voxel bukan sentimeter sebelum kalibrasi nyata.
- Detektor orang memakai checkpoint lokal SSDLite COCO dengan SHA-256 terikat. Kaca/objek bergerak tidak otomatis termask sempurna; anotasi baru dimulai `unreviewed`.
- Refinement manual dibatasi maksimal 2 ronde × 2 kandidat dengan preset S06/S07 yang dikenal; tidak mengganti kamera atau model secara bebas.

Sumber parameter: [configs/pipeline.yaml](../configs/pipeline.yaml), [pipeline_steps.py](../src/room_reconstruction/pipeline_steps.py), [run_full_depth.py](../scripts/run_full_depth.py). Format input/output kamera wajib mengikuti adapter proyek; dukungan model upstream tidak membuktikan akurasi skala pada rekaman pengguna.

## 5. Device, proses dan resource

Laptop menangani input, transfer, monitoring, HTML build, browser QA dan review. Server menangani komputasi audit/kamera/depth/geometri. Profil: paths.local.yaml (`../configs/paths.local.yaml`, lokal), paths.server.yaml (`../configs/paths.server.yaml`, lokal).

Server memiliki beberapa GPU NVIDIA bersama; pipeline hanya memakai satu UUID GPU yang diizinkan pada profil mesin privat, yang menjadi logical `cuda:0` setelah isolasi. Index fisik dapat berbeda; GPU lain tidak dipilih. Audit dan kamera berjalan pada CPU dengan CUDA disembunyikan; S02T, S05, S06, S06H dan render memakai GPU terpilih. Driver NVIDIA dibangun DKMS; bila Secure Boot aktif, kunci MOK mesin harus terdaftar (lihat [SETUP](SETUP.md)).

| Guard saat ini | Batas |
|---|---|
| RAM tersedia sebelum stage | ≥8 GiB |
| Disk server tersedia | ≥50 GiB |
| GPU terpilih sebelum inference | ≥14 GiB free, idle, tanpa compute process lain |
| Process tree host RSS | Target maksimum 6 GiB |
| Memori proses GPU | Target maksimum 14 GiB |
| PyTorch allocator | Cap sekitar 12 GiB |
| Grid TSDF GPU | Maksimum 262.144 blok (batas ekstraksi mesh Open3D 0.19); di atas itu voxel dibesarkan 25% lalu diulang. Grid dialokasikan penuh 3,4 GiB |
| LingBot-Map (S02T) | Allocator dibatasi ke 14 GiB dikurangi konteks CUDA yang diukur setelah model dibuat, jadi batas runner nvidia-smi 14 GiB dan RSS 6 GiB tetap. Depth head dimatikan (pose identik) dan worker `torch.compile` tidak dinyalakan, jadi RAM pohon proses sekitar 3,6 GiB untuk 381 frame. Saat OOM, keyframe interval naik 8 → 16; di atas itu job berhenti dengan alasan "video terlalu panjang". KV window tetap 64 karena window lebih kecil menurunkan kecocokan sambungan dari 73% ke 7–35%. Placement ditolak bila kecocokan sambungan < 50% kecocokan frame berurutan |
| CPU / workers | 4 thread / 2 workers |

Ketersediaan RAM/GPU berubah; angka audit lama bukan status live atau reservasi. Resource wait menunggu tindakan/resume, tidak melonggarkan batas diam-diam. Satu controller dashboard aktif memakai kernel lock yang diwariskan ke child; browser/backend dapat ditutup tanpa menghentikan controller/worker. Kontrak lock saat ini memakai `fcntl`, cocok untuk macOS/Linux yang digunakan proyek.

## 6. Penyimpanan dan artefak

```text
raw_videos/<capture>/source.MOV       Input yang disiapkan pengguna
raw_videos/uploads/<upload>/source.*  Upload browser lengkap
outputs/jobs/<job_id>/
  config/                            Konfigurasi per input
  stages/<stage>/<run_id>/            Attempt numerik immutable
  logs/                              Controller, worker dan stage
  qa/                                Browser QA dan preview live
  review/                            Paket dan keputusan review manual
  job.json, job-status.json           Identitas dan status
  stages.json, events.jsonl           Attempt dan kejadian server
  controller-progress.json           Fase controller lokal
  dashboard-snapshot.json            Cache ringkasan server
outputs/.run-index/                  Routing run-ID → path stage
outputs/.dashboard/                  Metadata controller / ZIP temporer
end_product/<job_id>/vNNN/
  mesh/                              Mesh detail GLB
  denah/                             Draft SVG/PNG
  room_tour/index.html               Viewer offline mandiri
  reports/                           Coverage, kegagalan dan review
  calibration.json                   Draft kalibrasi
  manifest.json, README.md            Checksum dan petunjuk
end_product/<job_id>/latest.json     Pointer versi dan status kualitas
```

Artefak diagnostik stage dapat meliputi NPZ float32, kamera JSON/COLMAP, PLY, PNG/JPEG dan MP4. Hanya bundle yang diperlukan yang diambil ke laptop; depth arrays/model weights tidak dikirim ke browser. ZIP unduhan dibangun sementara di disk dan dibuang setelah transfer.

Output eksperimen lama sudah dihapus atas persetujuan pengguna (2 dan 15 Desember 2026). Utilitas `scripts/archive_outputs.py` memakai Python stdlib, SHA-256, kernel lock, atomic no-replace rename macOS/Linux dan journal fsync untuk arsip dingin; tidak memiliki fungsi hapus. `.sync-files` mengatur source/doc; transfer media dan artefak dilakukan terpisah. SHA-256 dan fingerprint memeriksa reuse; run dari video lain tidak boleh dipakai ulang.

## 7. Stack yang belum dipakai dan batas hasil

MapAnything, DSINE, gsplat, Nerfstudio, DN-Splatter/AGS-Mesh, optimized Gaussian Splatting, tekstur resolusi tinggi, dan semantic architectural floorplan **belum menjadi jalur produk yang tersedia**. Checkpoint metric/nested lain di cache juga belum menjadi default pipeline. Riset ini opsional setelah masalah rekaman/geometri dan manfaatnya dibuktikan.

Denah sekarang berasal dari irisan geometri, sehingga furnitur/partisi dapat ikut terlihat. Room tour menampilkan triangle mesh berwarna vertex, bukan panorama 360 atau scene Gaussian. Capture iPhone biasa didukung; kamera 360 dan LiDAR tidak wajib. Coverage frame tidak menjamin seluruh permukaan ruangan terlihat, mesh watertight, atau ukuran meter akurat. Kalibrasi HTML adalah draft per-komponen dan memerlukan ukuran nyata serta validasi jarak lain.

## 8. Bukti dan navigasi

Regresi 15 Desember 2026: 543 tes Python lulus di laptop (36 dilewati karena Open3D/trimesh hanya ada di server; modul geometri diuji di `.venv-geometry` server). Validasi numerik dan browser QA per video tercatat di [PROGRESS](PROGRESS.md).

- [ARCHICON](ARCHICON.md): cara menjalankan dashboard.
- [WORKFLOW](../WORKFLOW.md): E2E, review dan refinement manual.
- [PRD](PRD.md): kebutuhan dan acceptance.
- [ROADMAP](ROADMAP.md): status dan prioritas.
- [PROGRESS](PROGRESS.md): hasil eksperimen bertanggal.

Referensi konsep upstream diperiksa melalui Context7; versi runtime tetap mengikuti bukti proyek: [DA3 API](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/docs/API.md), [PyCOLMAP](https://colmap.github.io/pycolmap/), [Open3D RGB-D integration](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html), [Three.js GLTFLoader](https://threejs.org/docs/#GLTFLoader). Lisensi checkpoint dan aset dicatat pada registry/artefak masing-masing; kemampuan upstream tidak otomatis diterapkan di proyek ini.
