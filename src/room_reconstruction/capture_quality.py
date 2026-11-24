"""Capture quality report for the person who recorded the video.

Descriptive only: it never drops frames or changes sampling. Reasons are proxies.
"""
from __future__ import annotations

# ponytail: thresholds calibrated on one take (lantai3-videopanjang); recalibrate when more takes are audited
DARK_MEAN_LUMA = 90.0
BRIGHT_FRACTION = 0.25
FAST_MOTION = 0.05
PRIMARY_SHARE = 0.25
RERECORD_MIN_SECONDS = 1.0
MAX_SEGMENTS = 40
REASONS = ("blur", "dark", "bright", "fast")

LABELS = {"blur": "Blur", "dark": "Terlalu gelap", "bright": "Terlalu terang",
          "fast": "Gerakan terlalu cepat", "unknown": "Penyebab tidak diketahui"}
GUIDANCE = {
    "blur": "Pelankan langkah dan tahan kamera stabil di bagian ini.",
    "dark": "Tambah pencahayaan atau nyalakan lampu sebelum merekam.",
    "bright": "Hindari mengarahkan kamera langsung ke jendela atau lampu.",
    "fast": "Putar dan gerakkan kamera lebih pelan, terutama saat berbelok.",
    "unknown": "Bagian ini tidak tersambung. Kemungkinan bisa diperbaiki saat proses tanpa rekam ulang.",
}
STATUS_LABELS = {"risk": "Berisiko · belum dikonfirmasi", "confirmed": "Terkonfirmasi setelah estimasi kamera"}
SEVERITY_LABELS = {"berat": "Berat", "sedang": "Sedang", "ringan": "Ringan"}
LIMITATIONS = [
    "Blur, pencahayaan, dan gerakan adalah metrik proxy, bukan label semantik.",
    "Kaca, pantulan, dan objek bergerak tidak dideteksi otomatis.",
]
EMPTY_TEXT = "Tidak ada segmen bermasalah."


def frame_reasons(frame: dict) -> list[str]:
    flags = {"blur": bool(frame.get("low_sharpness_relative")),
             "dark": frame["mean_luma"] < DARK_MEAN_LUMA,
             "bright": frame["bright_fraction"] > BRIGHT_FRACTION,
             "fast": frame["motion_score"] >= FAST_MOTION}
    return [reason for reason in REASONS if flags[reason]]


def _runs(bad: list[bool], bridge: int) -> list[list[int]]:
    """Index lists of bad frames; a run may span at most `bridge` good frames."""
    runs, current, good = [], [], 0
    for index, is_bad in enumerate(bad):
        if is_bad:
            current.append(index)
            good = 0
        elif current:
            good += 1
            if good > bridge:
                runs.append(current)
                current, good = [], 0
    if current:
        runs.append(current)
    return runs


def _severity(duration: float) -> str:
    return "berat" if duration >= 5.0 else "sedang" if duration >= 2.0 else "ringan"


def build_capture_report(frames: list[dict], range_seconds: tuple[float, float],
                         missing_frame_ids: set[str] | None) -> dict:
    rows = sorted(frames, key=lambda row: row["timestamp_seconds"])
    reasons = [frame_reasons(row) for row in rows]
    confirmed = missing_frame_ids is not None
    if confirmed:
        bad = [row["frame_id"] in missing_frame_ids for row in rows]
        runs = _runs(bad, 0)
        usable = len(rows) - sum(bad)
    else:
        runs = [run for run in _runs([bool(r) for r in reasons], 1) if len(run) >= 2]
        usable = sum(not r for r in reasons)
    start_range, end_range = float(range_seconds[0]), float(range_seconds[1])
    segments = []
    for run in runs:
        first, last = run[0], run[-1]
        start = start_range if first == 0 else (rows[first - 1]["timestamp_seconds"] + rows[first]["timestamp_seconds"]) / 2
        end = end_range if last == len(rows) - 1 else (rows[last]["timestamp_seconds"] + rows[last + 1]["timestamp_seconds"]) / 2
        counts = {reason: sum(reason in reasons[i] for i in run) for reason in REASONS}
        top = max(REASONS, key=lambda reason: counts[reason])
        primary = top if counts[top] >= PRIMARY_SHARE * len(run) and counts[top] > 0 else "unknown"
        duration = round(end - start, 3)
        segments.append({
            "start_seconds": round(start, 3), "end_seconds": round(end, 3), "duration_seconds": duration,
            "status": "gap" if confirmed else "risk", "frames": len(run), "reasons": counts,
            "primary_reason": primary, "severity": _severity(duration),
            "rerecord": confirmed and primary != "unknown" and duration >= RERECORD_MIN_SECONDS,
            "guidance": GUIDANCE[primary], "thumbnail_path": rows[run[len(run) // 2]].get("thumbnail_path"),
        })
    segments.sort(key=lambda segment: segment["duration_seconds"], reverse=True)
    segments = segments[:MAX_SEGMENTS]
    total = len(rows)
    return {"schema_version": 1, "status": "confirmed" if confirmed else "risk",
            "range_seconds": [start_range, end_range], "frames_total": total, "frames_usable": usable,
            "usable_percent": round(100.0 * usable / total, 1) if total else 0.0,
            "segments": segments, "rerecord_count": sum(segment["rerecord"] for segment in segments),
            "limitations": list(LIMITATIONS)}
