# Dokumentasi proyek

**Diperbarui:** 15 Desember 2026. Dokumentasi aktif mengikuti pipeline Hybrid satu dunia dan dashboard ArchiCon.

- [SETUP](SETUP.md): checkout source, contoh profil mesin, runtime server dan batas data privat yang tidak masuk Git.
- [CHANGELOG](../CHANGELOG.md): checkpoint dan perubahan selesai; [AGENTS](../AGENTS.md): aturan repository.
- [TECHSTACK](TECHSTACK.md): teknologi aktual, runtime/versi, model, resource, format artefak dan batas implementasi.
- [PRD](PRD.md): kebutuhan dan batas klaim.
- [ROADMAP](ROADMAP.md): milestone dan pekerjaan tersisa.
- [PROGRESS](PROGRESS.md): riwayat eksperimen dan bukti eksekusi bertanggal.
- [WORKFLOW](../WORKFLOW.md): command pengguna, urutan stage dan alur review manual.
- [ArchiCon](ARCHICON.md): dashboard web input, progress dan output.
- [Room tour](ROOM_TOUR.md): viewer arsitektur/interior, kontrol 3D/denah, kalibrasi dan HTML offline.
- [Scripts](../scripts/README.md) dan [konfigurasi](../configs/README.md): entrypoint stage dan file konfigurasi.
- Spec dan rencana (`superpowers/specs/`, `superpowers/plans/`, lokal): desain dan catatan kerja bertanggal; tidak ikut GitHub dan bukan perintah menjalankan ulang pekerjaan.

Semua command dijalankan dari root proyek, kecuali disebutkan berbeda. Source/doc mengikuti `.sync-files`; media, model dan output hasil ditransfer terpisah. Output lama yang disebut di PROGRESS bisa sudah dihapus; jangan menjalankan ulang inference hanya karena file tidak ada di laptop.

Jika dokumen berbeda: cara pakai mengikuti ARCHICON/WORKFLOW, teknologi mengikuti TECHSTACK dan konfigurasi/source yang dirujuknya, prioritas mengikuti ROADMAP, hasil eksperimen mengikuti PROGRESS bertanggal. Snapshot lama tidak membuktikan status resource atau job saat ini. Host/path mesin pada dokumentasi adalah contoh yang disanitasi.
