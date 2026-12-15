# Konfigurasi

Profil mesin aktif di-ignore. Checkout baru menyalin `paths.local.example.yaml` dan `paths.server.example.yaml` ke nama tanpa `.example`, lalu mengisi root/SSH/UUID sesuai mesin. Jangan menimpa profil workspace yang sudah berjalan. [Setup](../docs/SETUP.md).

| File | Peran |
|---|---|
| `paths.local.yaml` | Workspace laptop, review, dan target sinkronisasi |
| `paths.server.yaml` | Workspace server, satu GPU (`gpu_selector` = UUID), resource budget, dan sumber eksternal |
| `models.yaml` | Snapshot checkpoint yang dipin; pipeline memakai `da3_large_legacy` (DA3-LARGE) dan `lingbot_map_v1`, varian DA3 lain hanya tercatat |
| `pipeline.yaml` | Profil default: keyframe adaptive 2/4 fps, setelan kamera (sequential overlap 32, loop detection dengan vocabulary tree lokal, quadratic overlap, 8192 fitur pada threshold 0.002, kalibrasi, helper frame 10 fps, komponen minimal 10 frame), depth 756 px, Hybrid satu dunia, review manual |
| `pipeline.single-room.yaml` | Sama dengan default, dengan scope satu ruang (`scope.kind: single_room`) |
| `demo-video.example.yaml` | Contoh konfigurasi `scripts/render_demo.py` |

Path relatif di-resolve terhadap project root profil terpilih. Kredensial tidak ditaruh dalam konfigurasi.

Orchestrator membuat konfigurasi capture, anotasi, Hybrid dan export sendiri di `outputs/jobs/<job>/config/`. `--reuse-config FILE` (JSON) memakai ulang run yang sudah selesai, misalnya `{"audit_run": "...", "trajectory_run": "..."}`; run yang dipakai ulang divalidasi seperti run baru.
