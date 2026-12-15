# Hasil akhir

Job baru: `<job_id>/vNNN/`. Setiap versi berisi `mesh/world.glb`, `denah/world.*`, `room_tour/index.html`, `reports/` (termasuk `hybrid-fusion.json`), `calibration.json`, `manifest.json` dan README. `latest.json` pada folder job menunjuk versi terbaru beserta status review/kualitas.

Buka `room_tour/index.html` langsung di browser. File HTML offline; mesh detail dan denah menjadi file pendamping. Review pending berarti belum dinilai manual; completed hanya menyatakan komputasi selesai. Dimensi tetap relatif sampai ada ukuran nyata.

Detail stage/log/QA/review tetap pada [outputs](../outputs/README.md). Jangan mengubah file dalam versi finalized; manifest menyimpan checksum-nya. Pipeline membuat versi baru saat keputusan review diterapkan.
