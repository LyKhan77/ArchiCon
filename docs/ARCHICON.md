# ArchiCon

**Diperbarui:** 16 Oktober 2026. Pengguna melaporkan job baru selesai, overall OK; review formal tetap pending. History kini berisi job pengguna yang masih aktif pada layout, sedangkan eksperimen lama berada pada [arsip dingin](OUTPUTS_ARCHIVE.md). Produk final lama tetap dapat dibuka dari end_product/.

Dashboard HTML lokal untuk pipeline video → mesh, denah dan room tour. Nama dan dark mode mengikuti permintaan pengguna; bentuk siku, IBM Plex Sans lokal, garis tipis dan aksen IBM Blue mengikuti [DESIGN.md](../DESIGN.md) dengan adaptasi Carbon Gray100. Tidak memakai framework web tambahan atau CDN. Stack/runtime: [TECHSTACK.md](TECHSTACK.md). Status prioritas: [ROADMAP](ROADMAP.md).

## Jalankan

Dari root proyek di laptop:

```bash
rtk proxy .venv/bin/python scripts/serve_dashboard.py
```

Buka http://127.0.0.1:8765. Gunakan `--port 8766` jika port default dipakai aplikasi lain. Backend hanya mendengarkan localhost. Satu proses backend untuk workspace ini; semua tab browser memakai backend tersebut.

Akses dari device lain di jaringan yang sama (demo):

```bash
scripts/start_app.sh --lan
```

Terminal mencetak `http://<IP-LAN>:8765`; buka alamat itu dari device lain. **Tanpa login:** semua device di jaringan yang sama bisa melihat interior, mengunggah video dan menjalankan job. Pakai hanya di jaringan tepercaya, jangan di WiFi publik. Host selain localhost dan IP LAN yang terdeteksi tetap ditolak. Jika IP laptop berubah, start ulang. Tutup server (Ctrl+C) untuk menutup akses. macOS dapat meminta izin firewall untuk Python pada start pertama.

1. Pilih video dari perangkat atau pilih video yang sudah ada di raw_videos. Preview bergantung dukungan codec browser; pipeline tetap membaca video menggunakan decoder server.
2. Isi ID rekonstruksi baru: maksimal32karakter huruf/angka/underscore/hyphen. ID lama tidak ditimpa. Pilih scope `Full traversal`, `Single room`, atau `Connected area`; scope selain full traversal meminta nama area dan menerima timestamp opsional. Upload dibatasi20GiB dan ditulis bertahap ke raw_videos/uploads/UPLOAD/source.EXT; hanya upload lengkap yang muncul sebagai input.
3. Klik Mulai rekonstruksi. Job baru selalu fresh, tanpa reuse-config video acuan. Controller melakukan registrasi/checksum, sync kode/video, menjalankan worker server, mengambil artefak, membangun HTML dan menjalankan browser QA.
4. Tab Progress menunjukkan fase transfer/download/packaging/QA serta attempt stage numerik dari server. Tidak ada persentase komputasi atau ETA buatan. Persentase upload adalah jumlah byte browser → laptop, terpisah dari transfer SSH laptop → server. Preview audit/render muncul setelah file tersedia. Snapshot dapat tertinggal beberapa detik; gangguan SSH ditampilkan sebagai status stale.
   Bagian Kualitas Rekaman muncul setelah audit video (S02) dengan status "Berisiko · belum dikonfirmasi". Setelah estimasi kamera (S03), statusnya menjadi "Terkonfirmasi" berdasarkan frame yang tidak ter-register. Timeline menandai bagian terpakai (biru), berisiko (arsir kuning) dan gap (kosong, garis putus-putus). Klik segmen untuk memutar video sumber di detik tersebut. Daftar "Rekam ulang" hanya memuat gap terkonfirmasi minimal 1 detik dengan alasan terukur, misalnya blur, gelap, terlalu terang atau gerakan cepat. Setelah S03, ketajaman gap dibandingkan dengan median ketajaman frame yang ter-register di video yang sama. Di bawah 0,5 × median itu, gap ditandai "Blur / minim detail" dengan saran merekam area bertekstur, karena tidak ada model yang bisa menyambung rekaman seperti itu. Gap tanpa alasan terukur ditandai "Penyebab tidak diketahui" dan kemungkinan bisa diperbaiki saat proses. Unduh laporan (HTML) menghasilkan satu file offline untuk surveyor. Thumbnail interior ikut di dalam file, jadi bagikan hanya kepada orang yang berwenang. Alasan memakai metrik proxy; kaca, pantulan dan objek bergerak tidak dideteksi.
5. Tab Hasil akhir menyediakan room tour dalam iframe atau tab baru, denah, file mesh/laporan, sesi review global dan paketZIP. Produk tetap berada di end_product/JOB/vNNN, tanpa menyalin data depth mentah ke browser.

Room tour memakai workspace arsitektur/interior dark mode yang selaras dengan dashboard: thumbnail komponen, kontrol potongan model, canvas 3D, lembar denah terang dan pengukuran draft. Font juga embedded sehingga HTML tetap offline. Untuk job `lantai3_part1_1016_1525`, hasil terbaru adalah v002; refresh halaman jika sebelumnya masih membuka v001. [Panduan kontrol room tour](ROOM_TOUR.md).

## Satu dunia dan job yang berhenti

Setiap job baru menghasilkan satu dunia per video. Tab Progress menampilkan **Lintasan LingBot** (S02T) setelah audit dan **Penyatuan satu dunia** (S06H) setelah render; tidak ada pilihan atau kartu cek loop. Tour berisi satu komponen "Satu dunia" beserta daftar jeda lintasan dan bagian tanpa geometri.

Bila Hybrid tidak bisa jalan, status menjadi **Proses terhenti** dan catatan di bawah judul menyebut penyebabnya:

- **Video terlalu panjang** (S02T): "Video terlalu panjang untuk satu lintasan LingBot: memori GPU habis pada interval keyframe 16. Rekam ulang dalam beberapa take yang lebih pendek."
- **Kamera tidak cocok dengan lintasan** (S06H_place): "Kamera COLMAP tidak bisa ditempatkan pada lintasan LingBot. Rekam ulang dengan gerakan lebih pelan di area bertekstur."
- **Area tidak bisa disatukan** (S06H_place, tidak ada grup lagi yang bisa dilepas): "Area video tidak bisa disatukan menjadi satu dunia tanpa lapisan bertumpuk. Rekam ulang dengan gerakan lebih pelan di area bertekstur."
- **Tidak ada area kamera valid** (setelah S06): "Tidak ada area kamera yang valid. Rekam ulang dengan gerakan lebih pelan di area bertekstur."

Setiap alasan diakhiri "Lihat laporan Kualitas Rekaman di dashboard untuk bagian yang blur atau minim detail."

Tombol **Unduh laporan Kualitas Rekaman** di bawah catatan itu membuka laporan rekaman (bagian blur/minim detail) untuk merencanakan rekaman ulang. Job atau profil lama dengan gabungan area atau cek loop ditolak dengan "Jalankan ulang sebagai job baru."

## Ringkas storage

Untuk job yang sudah selesai dan punya `end_product`, tombol **Ringkas storage** di bawah daftar file hasil membebaskan ruang di server.

- Klik dulu menjalankan dry run: konfirmasi menampilkan ukuran depth per window, PLY kembar GLB, file identik (hardlink) dan total. Batal = tidak ada yang berubah.
- Setuju: file tersebut dihapus atau di-hardlink di server, catatan `compaction/compaction-NNN.json` disimpan, lalu kartu menampilkan `Diringkas: −X GB`.
- Produk akhir, kamera, depth akhir per frame, GLB, render, laporan dan semua salinan lokal tidak disentuh.
- Refinement atau resume job itu sesudahnya menghitung ulang depth (GPU, perlu konfirmasi) dan surface.
- CLI: `rtk proxy .venv/bin/python scripts/run_pipeline.py compact --job-id JOB --dry-run`, lalu tanpa `--dry-run`.

## Video demo

MP4 demo dibuat dari job yang sudah selesai; tidak ada stage yang dijalankan ulang dan tidak memakai GPU.

```bash
cp configs/demo-video.example.yaml outputs/demo/config.yaml   # sekali; ubah rentang split view
rtk proxy .venv/bin/python scripts/render_demo.py --output outputs/demo/test-5s.mp4 --max-seconds 5
rtk proxy .venv/bin/python scripts/render_demo.py --fetch-logs --output outputs/demo/archicon-demo.mp4
```

Isi: satu kalimat ArchiCon, kartu 01 Input video dan 02 Progres, replay stage per job (label `Replay dari job selesai`, tahap pakai ulang diberi `dari run sebelumnya` atau `run E3`), daftar hasil, lalu split view video sumber dan model 3D dari pose kamera tercatat. Celah kamera lebih dari 2 detik ditahan pada pose terakhir dengan label `Tidak terekonstruksi`. Durasi stage hanya ditampilkan jika tercatat (`report.json` atau `progress.log`; `--fetch-logs` menyalin hanya `progress.log` dari server, read-only). Video sumber dicek SHA-256 terhadap job. Output dibuat eksklusif di `outputs/demo/` (git-ignored) dan tidak menimpa file yang ada. Video berisi interior: jangan unggah ke layanan luar.

## Pemulihan dan review

Pengunci controller dipegang proses detached, sehingga reload/penutupan browser atau restart backend tidak membuka slot job kedua. Pembatas ini mengatur controller dari dashboard; resource/GPU guard pipeline tetap memeriksa proses lain di server. Dashboard tidak mengantrekan job atau menurunkan batas resource.

Saat controller berhenti/gagal atau menunggu resource, klik Lanjutkan proses setelah penyebab selesai. Resume memanfaatkan artefak yang lolos pemeriksaan pipeline. Jika worker server masih hidup, controller mengambil kembali monitoring. Tidak ada tombol menghentikan proses server lain.

Komputasi selesai berbeda dari kualitas diterima. Pada Tab Hasil akhir, sesi review global menyediakan Accept, Need review, dan Reject/perlu rekaman ulang. Reject meminta alasan dan dipetakan internal ke `needs_capture`; Accept dengan gap menjadi `accepted_partial`. Review tetap lokal dan manual, tanpa agent/LLM. JSON/CLI `apply-review` tetap tersedia untuk review detail. Denah masih draft dan berskala relatif sampai ukuran nyata dikalibrasi dalam room tour; processed-frame coverage tidak membuktikan seluruh permukaan ruangan lengkap. Scope hanya mengatur label/provenance dan pilihan frame, bukan klaim kelengkapan.

## Implementasi

- web/dashboard/: halaman, CSS, JS, font dan lisensi lokal.
- scripts/serve_dashboard.py: serverHTTP localhost; `--lan` menambah alamat LAN, tanpa login.
- scripts/start_app.sh: pembungkus start dari root proyek.
- scripts/dashboard_controller.py: wrapper resume dengan kernel lock yang diwariskan.
- src/room_reconstruction/dashboard_service.py: upload streaming, registrasi/controller, file publik dan ZIP.
- src/room_reconstruction/dashboard_http.py: HTTP/API, byte-range video, pemeriksaan Host/origin/token.
- src/room_reconstruction/dashboard_snapshot.py: ringkasan stage/log bounded di server.
- outputs/.dashboard/: metadata controller dan ZIP temporer; ZIP dibuang setelah download.
- outputs/jobs/JOB/controller-progress.json: fase controller; dashboard-snapshot.json: cache progress server.
- outputs/jobs/JOB/logs/dashboard-controller.log dan qa/live/: log serta preview proses.

Input model dan kredensial SSH tetap pada lingkungan yang sudah dikonfigurasi; tidak ada pengisian credential di browser. Koneksi yang dipakai backend adalah SSH laptop yang sama dengan CLI pipeline.

## Bukti yang tersedia

QA desktop/mobile dashboard historis lulus;246tes lokal (242lulus,4dilewati) dan74tes pipeline/dashboard server. Integrasi `archicon_cache_001` membuktikan packaging HTTP/transport/QA dari cache video acuan, bukan inference rekaman baru. Fresh numerical layout regression terpisah: `layout_smoke_001`,60/60frame. Bukti historis: verification.json (`../outputs/dashboard_qa/verification.json`, lokal). Pembaruan room tour v002 lolos258tes lokal (254lulus,4dilewati),7tes JS kalibrasi serta QA offline seluruh komponen dan integrasi HTTP/ZIP. Pengguna melaporkan video baru overall OK; review kualitas formal tetap pending.
