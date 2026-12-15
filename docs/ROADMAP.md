# ROADMAP — ArchiCon

**Status:** diperbarui 15 Desember 2026. Pipeline Hybrid satu dunia adalah satu-satunya jalur: lintasan LingBot-Map v1 menyatukan komponen kamera COLMAP, geometri tetap dari COLMAP + DA3. Setelan kamera baru (kalibrasi, loop detection, helper frame, buang frame dengan lompatan mustahil) menjadi default untuk semua job. Pengguna menilai tour `hyb2-workshop`, `hyb2-lantai3` dan `hyb3-lantai2` sudah oke; video panjang 654 frame jauh lebih baik dengan sisa jeda lintasan dan noise. Review kualitas tetap manual.

Rujukan: [PRD](PRD.md), [TECHSTACK](TECHSTACK.md), [ARCHICON](ARCHICON.md), [WORKFLOW](../WORKFLOW.md), [PROGRESS](PROGRESS.md).

## 1. Jalur produk saat ini

Video → audit orientasi/PTS/keyframe → lintasan LingBot-Map v1 (S02T) → PyCOLMAP CPU → komponen kamera terverifikasi → DA3 depth per komponen (skala per frame dari titik COLMAP) → mask/filter/TSDF GPU → render → penempatan komponen pada lintasan, bridge DA3, fusi satu dunia (S06H) → denah dan mesh viewer → HTML offline → browser QA → review manual.

Laptop menjalankan ArchiCon/controller, SSH/rsync, packaging dan QA. Server menjalankan audit, lintasan, kamera, inference dan geometri dengan runtime terpisah. Hanya satu UUID GPU pada profil aktif yang diizinkan; semua guard RAM/disk/GPU tetap berlaku. Bila Hybrid tidak bisa jalan, job berhenti dengan alasan; tidak ada delivery area terpisah. MapAnything, Gaussian Splatting dan denah arsitektur semantik belum diterapkan.

## 2. Milestone yang selesai

| Milestone | Hasil yang tersedia | Batas bukti |
|---|---|---|
| Workspace dan resource | Profil lokal/server, runtime audit/lingbot/inference/geometry, guard dan provenance | Runtime inference masih mewarisi package sistem/user; ketersediaan resource bukan reservasi |
| Audit video | Rotasi, durasi/PTS, frame hash, sharpness/exposure, contact sheet, keyframe adaptive, laporan Kualitas Rekaman | Keyframe/coverage bukan bukti seluruh interior terlihat |
| Kamera | Sequential + loop detection + quadratic overlap, kalibrasi intrinsics, helper frame, buang frame dengan lompatan mustahil, undistortion | Bagian tanpa tekstur tetap bisa tanpa kamera |
| Hybrid satu dunia | S02T lintasan LingBot, S06H_place (Sim3 + ICP + pose graph, gerbang sambungan), S06H_bridges (DA3 untuk frame tanpa kamera), S06H_fuse (kepemilikan + TSDF GPU) | Lintasan yang putus dan bagian minim detail disebut sebagai keterbatasan di tour |
| Depth dan mesh | DA3-LARGE, window bounded, skala per frame dari titik COLMAP, buang frame dengan depth tidak andal, mask orang/anotasi, TSDF GPU | Mask kaca tidak lengkap, holes/outlier mungkin ada, skala relatif |
| Denah dan viewer | Draft SVG/PNG, peta warna top-down, mesh viewer ±100 MB, orbit/roof clipping/viewpoints/playback, HTML offline, kalibrasi JSON | Bukan denah arsitektur semantik atau panorama 360; acuan nyata belum ada |
| Orchestrator | run/status/resume/repackage/compact, worker detached, fingerprint/hash, reuse run, produk versi baru | Completed berarti komputasi selesai, bukan kualitas diterima |
| Review/refinement | Handoff JSON manual, sesi review web, preset S06/S07 maksimal 2 ronde × 2 kandidat | Tidak memanggil agent/LLM otomatis; tidak melakukan completion geometri |
| ArchiCon | Input/upload/preview, history, progress/log, resume, hasil/ZIP, scope job, dashboard LAN | Backend lokal tetap dibutuhkan untuk UI; satu controller dashboard aktif |

## 3. Bukti pengujian

| Job | Hasil |
|---|---|
| `hyb2-workshop` | 167/167 keyframe dalam satu dunia; floaters p90 20% → 11% dibanding tour Hybrid pertama |
| `hyb2-lantai3` | 306/306; jeda lintasan 4 → 0; stacking 3,9% → 2,0% |
| `hyb3-lantai2` | 381/381; area tanpa verifikasi 27% → 0; floaters p90 54,5% → 14,4% |
| `hyb-panjang-e4/v004` | 571/654 dalam satu dunia (sebelumnya 92); 24 jeda lintasan tersisa |

Angka dan metode ada di [PROGRESS](PROGRESS.md). Regresi source: 543 tes Python lulus di laptop, modul geometri diuji di server.

## 4. Prioritas berikutnya

- [ ] Uji rekaman baru dengan setelan default; periksa jeda lintasan, noise dan laporan fusi.
- [ ] Video panjang: kurangi sisa jeda lintasan (40–47, 60–62, 73–74, 139–149, 155–157 s) dan noise pada 148–186 s.
- [ ] Fusi dekat batas host RSS 6 GiB pada video panjang; video yang lebih panjang bisa berhenti di sana.
- [ ] Gerbang sambungan membandingkan frame dua grup walau waktunya berjauhan; perbaiki bila menolak grup yang benar.
- [ ] Ambil acuan dimensi nyata serta beberapa jarak validasi untuk denah meter.

Tidak menjalankan ulang inference besar hanya untuk mengubah dokumentasi atau tanpa temuan yang membenarkan. Status accepted_partial/needs_capture tidak boleh disamakan dengan full-room reconstruction complete.

## 5. Setelah review rekaman independen

| Prioritas | Pekerjaan | Gate / bukti sebelum selesai |
|---|---|---|
| 1 | Capture area yang tidak terlihat atau sambungan lemah | View dari dalam ruangan, overlap translasi, dan perbandingan coverage hasil baru |
| 2 | Kalibrasi ukuran nyata | Satu referensi terukur dan beberapa jarak validasi independen; laporan error ukuran |
| 3 | Denah semantik | Review dinding/pintu/furnitur dan batas ruangan; jangan menutup polygon dari gap tanpa bukti |
| 4 | Detail/resolusi/tekstur | Benchmark bounded dengan kamera, frame dan viewpoint pembanding yang sama |
| 5 | Diagnostik operasional tambahan | Reconciliation worker stale dan visual failure package ketika semua komponen gagal |

## 6. Riset opsional yang ditunda

MapAnything initializer/conditioning, checkpoint DA3 metric/nested lain, DSINE, optimized scene/splat dan DN-Splatter/AGS-Mesh bukan dependency MVP sekarang. LingBot-Map v2 sudah diuji dan ditutup (2026-12-07). Uji hanya jika kegagalan atau kebutuhan kualitas membenarkan; catat model/revision/lisensi dan bandingkan A/B dengan budget/input yang sama.

Multi-take/multi-floor, kamera 360, collision/walk, CAD/DXF/PDF, layanan multiuser dan deployment publik juga belum diterapkan.
