# Room tour — ArchiCon

**15 Desember 2026.** Viewer HTML memakai identitas ArchiCon dengan desain workspace arsitektur/interior: Carbon Gray100, IBM Plex Sans, garis tipis, kontrol siku dan aksen IBM Blue. Acuan: [DESIGN.md](../DESIGN.md). Dashboard dan viewer memakai warna/font yang sama; denah ditampilkan pada lembar gambar terang di dalam aplikasi dark mode.

## Buka hasil

Pada dashboard, pilih job → **Hasil akhir** → **Buka HTML** untuk area tampilan lebih luas. Viewer juga dapat dibuka langsung dari `end_product/JOB/vNNN/room_tour/index.html` tanpa backend atau internet. Font, mesh viewer, bukti denah, data kamera, JavaScript dan CSS ditanam di HTML; tidak ada CDN atau font jaringan.

Job Hybrid menghasilkan satu komponen **Satu dunia** yang memuat semua kamera yang tertempatkan. Paket lama dengan beberapa komponen tetap terbuka dengan kontrol yang sama.

## Kontrol ruang

- Desktop: navigasi komponen di kiri menampilkan nama, thumbnail denah asli dan jumlah kamera komponen. Mobile: gunakan dropdown komponen di atas viewer. Pemilihan selalu tersinkron.
- **Tur 3D**: geser untuk orbit, roda/cubit untuk zoom, klik kanan untuk pan. **Ikhtisar** mengembalikan tampilan keseluruhan komponen. Potongan atap membuka bagian atas model saat ikhtisar; kontrol dinonaktifkan saat memakai kamera rekaman atau denah.
- **Putar tur rekaman** memutar semua komponen sesuai urutan waktu rekaman. Slider kamera tetap mengikuti pose dan timestamp komponen aktif. Saat berada pada kamera rekaman, geser atau tekan tombol panah untuk melihat sekitar dari posisi yang sama.
- **Urutan waktu rekaman** adalah strip di bawah slider. Segmen biru terverifikasi; area abu-abu bergaris adalah jeda. Setiap segmen dan jeda memiliki label teks. Klik segmen untuk melompat ke kamera pertamanya.
- **Kartu jeda.** Saat pindah ke komponen lain, kartu `Jeda m:ss–m:ss · tidak tersambung` tampil 1,5 detik lalu memudar ke komponen berikutnya. Jeda di dalam satu komponen tertulis `Jeda sumber … · lintasan tidak diinterpolasi`. Tidak ada transisi kamera buatan, karena posisi antar-komponen belum diketahui. Pause selama kartu tampil membatalkan perpindahan.
- **Denah 2D**: bukti irisan, garis geometri, lintasan dan kamera ditampilkan pada lembar gambar. Kamera pada denah dapat dipilih untuk membuka sudut rekamannya. Tombol **Peta warna** menampilkan atau menyembunyikan peta warna dari atas (permukaan di bawah potongan plafon; area tak terekam tetap kosong). Tombol Bukti irisan mengatur overlay; Unduh SVG menyimpan gambar dan metadata kalibrasi draft.
- Klik dua titik pada denah untuk mengukur proyeksi X/Z. Masukkan panjang nyata segmen tersebut untuk kalibrasi draft. Simpan JSON sebelum menutup HTML; muat kembali hanya pada mesh dengan hash yang sama. Draft setiap komponen terpisah.
- **Info sumber** memuat asal data dan batas rekonstruksi. Navigasi tab mendukung tombol panah kiri/kanan serta Home/End, dengan indikator fokus keyboard.

Jumlah sudut rekaman pada header menghitung frame-ID unik lintas-komponen. Bentang geometri tetap diberi satuan u sampai ada acuan nyata. Pada paket lama dengan beberapa komponen, tiap komponen memiliki world independen; denah merupakan irisan geometri, belum denah arsitektur semantik, dan estimasi meter belum hasil survei.

Pada job Hybrid, **Info sumber** juga mencantumkan keterbatasan dari laporan fusi (`reports/hybrid-fusion.json`): jeda lintasan tanpa kamera, frame bridge yang belum terverifikasi dan bagian minim detail yang hanya punya jalur tanpa geometri. Lubang dan permukaan ganda masih mungkin ada.

## Implementasi dan bukti

Template/styles/interaksi: `web/tour/`. `web/build.mjs` menyematkan font dari `web/dashboard/fonts/` beserta lisensi OFL; Three.js dan esbuild tetap pada pin proyek.

Pipeline menjalankan browser QA offline (desktop dan mobile) pada setiap delivery dan menyimpan laporannya di `outputs/jobs/JOB/qa/vNNN/`.
