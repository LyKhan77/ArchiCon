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
# Low detail: sharpness below half the median of the frames the camera stage registered in the same video
# (lantai3_part2: unregistered stretches 0.39x, registered frames 1x). Shared with scaffold_fuse.
LOW_DETAIL_FRACTION = 0.5
REASONS = ("blur", "dark", "bright", "fast")

LABELS = {"blur": "Blur / minim detail", "dark": "Terlalu gelap", "bright": "Terlalu terang",
          "fast": "Gerakan terlalu cepat", "unknown": "Penyebab tidak diketahui"}
GUIDANCE = {
    "blur": "Pelankan langkah, tahan kamera stabil, dan arahkan ke area bertekstur (perabot, sudut ruangan); "
            "jangan lama menyorot dinding polos, lantai, atau plafon.",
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
    confirmed = missing_frame_ids is not None
    registered = [row["sharpness"] for row in rows if confirmed and row["frame_id"] not in missing_frame_ids and "sharpness" in row]
    if registered:  # after the camera stage, judge detail against the frames it could register in this video
        limit = LOW_DETAIL_FRACTION * sorted(registered)[len(registered) // 2]
        rows = [dict(row, low_sharpness_relative=bool(row.get("low_sharpness_relative")) or row.get("sharpness", limit) < limit)
                for row in rows]
    reasons = [frame_reasons(row) for row in rows]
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


def _clock(seconds: float) -> str:
    whole = int(round(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _range(start: float, end: float) -> str:
    """Floor/ceil so a sub-second segment never reads as 0:00–0:00."""
    import math
    return f"{_clock(math.floor(start))}–{_clock(math.ceil(end))}"


def _status(segment: dict) -> str:
    """Whitelisted CSS class; the report may come from a remote snapshot."""
    return "gap" if segment.get("status") == "gap" else "risk"


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _timeline(report: dict) -> str:
    start, end = report["range_seconds"]
    span = max(end - start, 1e-9)
    bars = []
    for segment in report["segments"]:
        left = 100 * (segment["start_seconds"] - start) / span
        width = max(0.4, 100 * segment["duration_seconds"] / span)
        status = _status(segment)
        label = "Berisiko" if status == "risk" else "Gap"
        bars.append(f'<span class="seg {status}" style="left:{left:.2f}%;width:{width:.2f}%" '
                    f'title="{label} {_range(segment["start_seconds"], segment["end_seconds"])}"></span>')
    return (f'<div class="timeline" role="img" aria-label="Timeline {_clock(start)}–{_clock(end)}">{"".join(bars)}</div>'
            f'<div class="axis"><span>{_clock(start)}</span><span>{_clock(end)}</span></div>'
            '<p class="legend"><span class="key ok"></span>Terpakai <span class="key risk"></span>Berisiko '
            '<span class="key gap"></span>Gap terkonfirmasi</p>')


def render_capture_report_html(report: dict, job_id: str, thumbnails: dict[str, bytes]) -> str:
    """One offline HTML file for the surveyor; thumbnails inline, no external URL."""
    import base64
    from html import escape

    def item(segment: dict) -> str:
        image = thumbnails.get(segment.get("thumbnail_path") or "")
        figure = (f'<img alt="Frame {escape(_clock(segment["start_seconds"]))}" '
                  f'src="data:image/jpeg;base64,{base64.b64encode(image).decode()}">' if image else "")
        tag = '<span class="tag">Rekam ulang</span>' if segment["rerecord"] else ""
        return (f'<article class="item {_status(segment)}">{figure}<div><h3>'
                f'{_range(segment["start_seconds"], segment["end_seconds"])} · '
                f'{escape(LABELS[segment["primary_reason"]])} {tag}</h3>'
                f'<p class="meta">{escape(SEVERITY_LABELS[segment["severity"]])} · '
                f'{segment["duration_seconds"]:.1f} dtk · {_int(segment["frames"])} frame</p>'
                f'<p>{escape(segment["guidance"])}</p></div></article>')

    rerecord = sorted((s for s in report["segments"] if s["rerecord"]), key=lambda s: s["start_seconds"])
    rows = "".join(f'<tr><td>{_range(s["start_seconds"], s["end_seconds"])}</td>'
                   f'<td>{escape(LABELS[s["primary_reason"]])}</td><td>{escape(s["guidance"])}</td></tr>'
                   for s in rerecord)
    table = (f'<table><thead><tr><th>Waktu</th><th>Alasan</th><th>Saran</th></tr></thead><tbody>{rows}</tbody></table>'
             if rows else '<p class="muted">Tidak ada bagian yang perlu direkam ulang.</p>')
    items = "".join(item(s) for s in report["segments"]) or f'<p class="muted">{EMPTY_TEXT}</p>'
    limits = "".join(f"<li>{escape(text)}</li>" for text in report["limitations"])
    css = (":root{color-scheme:dark}body{margin:0;background:#161616;color:#f4f4f4;"
           "font:14px/1.5 'IBM Plex Sans',system-ui,sans-serif;letter-spacing:.16px}"
           "main{max-width:960px;margin:0 auto;padding:40px 24px}h1{font-weight:300;font-size:32px;margin:0 0 8px}"
           "h2{font-weight:400;font-size:20px;border-bottom:1px solid #525252;padding-bottom:8px;margin:32px 0 16px}"
           "h3{font-size:16px;font-weight:400;margin:0}.muted,.meta{color:#a8a8a8}.status{display:inline-block;"
           "border:1px solid #525252;padding:2px 8px;margin-right:12px}.score{font-size:24px;font-weight:300}"
           ".timeline{position:relative;height:28px;background:#0f62fe;margin-top:16px}"
           ".seg{position:absolute;top:0;bottom:0}.seg.risk,.key.risk{background:repeating-linear-gradient("
           "45deg,#f1c21b 0 4px,#161616 4px 8px)}.seg.gap,.key.gap{background:#161616;border:1px dashed #8d8d8d}"
           ".key{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 6px 0 16px}"
           ".key.ok{background:#0f62fe;margin-left:0}.axis{display:flex;justify-content:space-between;color:#a8a8a8}"
           "table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #393939;"
           "vertical-align:top}th{color:#c6c6c6;font-weight:400}.item{display:grid;grid-template-columns:160px 1fr;"
           "gap:16px;padding:16px 0;border-bottom:1px solid #393939}.item img{width:160px;height:auto}"
           ".item p{margin:4px 0}.tag{border:1px solid #f1c21b;color:#f1c21b;font-size:12px;padding:0 6px;"
           "margin-left:8px}@media(max-width:600px){.item{grid-template-columns:1fr}}"
           "@media print{body{background:#fff;color:#161616}}")
    return ("<!doctype html><html lang=\"id\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>Laporan Kualitas Rekaman — {escape(job_id)}</title><style>{css}</style></head><body><main>"
            f"<h1>Laporan Kualitas Rekaman — {escape(job_id)}</h1>"
            f'<p><span class="status">{escape(STATUS_LABELS[report["status"]])}</span>'
            f'<span class="score">{report["usable_percent"]:.1f}% frame terpakai</span> '
            f'<span class="muted">({_int(report["frames_usable"])} dari {_int(report["frames_total"])})</span></p>'
            f"{_timeline(report)}<h2>Perlu rekam ulang</h2>{table}"
            f"<h2>Semua segmen bermasalah</h2>{items}<h2>Batasan</h2><ul>{limits}</ul></main></body></html>")
