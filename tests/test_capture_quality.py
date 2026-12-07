"""Capture quality report: descriptive proxies for the person who recorded the video."""
import unittest

from room_reconstruction.capture_quality import (GUIDANCE, LIMITATIONS, build_capture_report, frame_reasons,
                                                 render_capture_report_html)


def frame(i, t, **flags):
    row = {"frame_id": f"f{i:03d}", "timestamp_seconds": t, "low_sharpness_relative": False,
           "mean_luma": 140.0, "bright_fraction": 0.0, "motion_score": 0.01,
           "thumbnail_path": f"t/{i}.jpg"}
    row.update(flags)
    return row


def series(start, stop, step=0.5):
    count = round((stop - start) / step)
    return [frame(i, start + i * step) for i in range(count)]


class CaptureQualityTests(unittest.TestCase):
    def test_frame_reasons_thresholds(self):
        self.assertEqual(frame_reasons(frame(0, 0, mean_luma=89.9)), ["dark"])
        self.assertEqual(frame_reasons(frame(0, 0, mean_luma=90.0)), [])
        self.assertEqual(frame_reasons(frame(0, 0, bright_fraction=0.26)), ["bright"])
        self.assertEqual(frame_reasons(frame(0, 0, motion_score=0.05)), ["fast"])
        self.assertEqual(frame_reasons(frame(0, 0, low_sharpness_relative=True, mean_luma=50)), ["blur", "dark"])

    def test_risk_mode_bridges_one_good_frame_and_drops_singletons(self):
        frames = series(0.0, 10.0)
        for row in frames:
            if row["timestamp_seconds"] in (2.0, 2.5, 3.5, 8.0):
                row["low_sharpness_relative"] = True
        report = build_capture_report(frames, (0.0, 10.0), None)
        self.assertEqual(report["status"], "risk")
        self.assertEqual(len(report["segments"]), 1)
        segment = report["segments"][0]
        self.assertEqual(segment["frames"], 3)
        self.assertEqual((segment["start_seconds"], segment["end_seconds"]), (1.75, 3.75))
        self.assertEqual(segment["status"], "risk")
        self.assertIs(segment["rerecord"], False)
        self.assertEqual(report["frames_usable"], len(frames) - 4)

    def test_confirmed_mode_uses_missing_ids_and_primary_share(self):
        frames = series(0.0, 10.5)
        missing = [row for row in frames if 4.0 <= row["timestamp_seconds"] <= 8.0]
        self.assertEqual(len(missing), 9)
        ids = {row["frame_id"] for row in missing}
        for row in missing[:2]:
            row["low_sharpness_relative"] = True
        segment = build_capture_report(frames, (0.0, 10.5), ids)["segments"][0]
        self.assertEqual(segment["primary_reason"], "unknown")
        self.assertIs(segment["rerecord"], False)
        self.assertEqual(segment["guidance"], GUIDANCE["unknown"])
        missing[2]["low_sharpness_relative"] = True
        report = build_capture_report(frames, (0.0, 10.5), ids)
        segment = report["segments"][0]
        self.assertEqual(report["status"], "confirmed")
        self.assertEqual(segment["status"], "gap")
        self.assertEqual(segment["primary_reason"], "blur")
        self.assertIs(segment["rerecord"], True)
        self.assertEqual(segment["severity"], "sedang")
        self.assertEqual(report["rerecord_count"], 1)
        self.assertEqual(report["frames_usable"], len(frames) - 9)

    def test_confirmed_gap_of_low_detail_frames_is_blamed_on_blur_not_unknown(self):
        # lantai3_part2: frames the camera stage could not register are ~0.4x as sharp as the registered ones, yet too
        # sharp for the S02 flag (0.35 x the median of all selected frames).
        frames = [dict(row, sharpness=400.0) for row in series(0.0, 10.5)]
        missing = [row for row in frames if 4.0 <= row["timestamp_seconds"] <= 8.0]
        for row in missing:
            row["sharpness"] = 150.0
        segment = build_capture_report(frames, (0.0, 10.5), {row["frame_id"] for row in missing})["segments"][0]
        self.assertEqual(segment["primary_reason"], "blur")
        self.assertIs(segment["rerecord"], True)
        self.assertIn("tekstur", segment["guidance"])

    def test_scope_range_bounds_first_and_last_segment(self):
        frames = series(30.0, 60.0)
        ids = {frames[0]["frame_id"], frames[-1]["frame_id"]}
        report = build_capture_report(frames, (30.0, 60.0), ids)
        self.assertEqual(report["range_seconds"], [30.0, 60.0])
        self.assertIn(30.0, [s["start_seconds"] for s in report["segments"]])
        self.assertIn(60.0, [s["end_seconds"] for s in report["segments"]])

    def test_clean_video_has_empty_segments(self):
        report = build_capture_report(series(0.0, 5.0), (0.0, 5.0), set())
        self.assertEqual(report["segments"], [])
        self.assertEqual(report["usable_percent"], 100.0)
        self.assertEqual(report["rerecord_count"], 0)
        self.assertEqual(report["limitations"], LIMITATIONS)

    def test_segments_capped_and_sorted_longest_first(self):
        frames = series(0.0, 50.0)
        ids = {row["frame_id"] for i, row in enumerate(frames) if i % 2 == 0}
        segments = build_capture_report(frames, (0.0, 50.0), ids)["segments"]
        self.assertEqual(len(segments), 40)
        durations = [s["duration_seconds"] for s in segments]
        self.assertEqual(durations, sorted(durations, reverse=True))

    def test_thumbnail_comes_from_middle_bad_frame(self):
        frames = series(0.0, 5.0)
        ids = {row["frame_id"] for row in frames[2:5]}
        frames[3]["thumbnail_path"] = None
        segment = build_capture_report(frames, (0.0, 5.0), ids)["segments"][0]
        self.assertIsNone(segment["thumbnail_path"])

    def test_html_export_is_offline_and_escaped(self):
        frames = series(0.0, 10.0)
        missing = [row for row in frames if 2.0 <= row["timestamp_seconds"] <= 5.0]
        for row in missing:
            row["low_sharpness_relative"] = True
        report = build_capture_report(frames, (0.0, 10.0), {row["frame_id"] for row in missing})
        thumb = report["segments"][0]["thumbnail_path"]
        page = render_capture_report_html(report, "a<b", {thumb: b"\xff\xd8jpeg"})
        self.assertIn("data:image/jpeg;base64,", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)
        self.assertIn("a&lt;b", page)
        self.assertIn(LIMITATIONS[1], page)
        self.assertIn("Perlu rekam ulang", page)
        self.assertIn("0:02", page)

    def test_html_subsecond_segment_range_is_not_zero_width(self):
        frames = series(0.0, 5.0)
        report = build_capture_report(frames, (0.0, 5.0), {frames[0]["frame_id"]})
        self.assertIn("0:00–0:01", render_capture_report_html(report, "job", {}))

    def test_html_export_escapes_untrusted_status_and_counts(self):
        frames = series(0.0, 5.0)
        report = build_capture_report(frames, (0.0, 5.0), {frames[2]["frame_id"]})
        report["segments"][0]["status"] = 'gap"><script>alert(1)</script>'
        report["segments"][0]["frames"] = "1<script>"
        report["frames_total"] = "<script>"
        self.assertNotIn("<script>", render_capture_report_html(report, "job", {}))


if __name__ == "__main__":
    unittest.main()
