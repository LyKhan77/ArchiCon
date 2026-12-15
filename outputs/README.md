# Output internal pipeline

Job baru disimpan di `jobs/<job_id>/`:

```text
job.json, job-status.json, worker-status.json, bundle.json
config/                       # Machine, capture, mask, exporter config
logs/                         # Worker, launcher, telemetry log stage, transfer list
stages/<stage>/<run_id>/       # Attempt numerik immutable
qa/<delivery_version>/        # Screenshot dan laporan browser
review/round_NN/request_NNN/   # Snapshot bukti, schema, hasil review manual
stages.json, events.jsonl      # Checkpoint dan event log
```

`.run-index/` menghubungkan run-ID CLI dengan lokasi stage; ikut diverifikasi saat transfer. `.locks/` berisi lock GPU bersama.

Output eksperimen lama sudah dihapus setelah konfirmasi pengguna; riwayatnya ada di [PROGRESS](../docs/PROGRESS.md). `run_pipeline.py compact --job-id ID [--dry-run]` (atau tombol dashboard **Ringkas storage**) membebaskan ruang server pada job yang sudah selesai dan dikirim; produk final tidak disentuh. `scripts/archive_outputs.py` memindahkan kelompok output ke arsip dingin dengan manifest SHA bila diperlukan; memindahkan pada disk yang sama tidak mengurangi pemakaian kapasitas.

Hasil untuk dibagikan ada di [end_product](../end_product/README.md). Alur penggunaan: [WORKFLOW](../WORKFLOW.md).
