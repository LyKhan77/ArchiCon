"""Resource policy tests need neither CUDA nor third-party packages."""
import importlib.util
import io
import os
import json
from pathlib import Path
import sys
import unittest
from unittest import mock
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SPEC = importlib.util.find_spec("room_reconstruction.resources")
if SPEC:
    from room_reconstruction import resources as r
else:
    r = None

GIB = 1024 ** 3
UUID0 = "GPU-11111111-1111-1111-1111-111111111111"
UUID1 = "GPU-22222222-2222-2222-2222-222222222222"
CSV = f"0, {UUID0}, NVIDIA RTX 5090, 32768, 24576, 0\n1, {UUID1}, NVIDIA RTX 5090, 32768, 20480, 0\n"


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(r, "resource policy module must exist")
        self.gpus = r.parse_gpu_csv(CSV)
        self.policy = r.ResourcePolicy.from_mapping({
            "min_gpu_free_gib": 14, "min_host_available_gib": 8,
            "min_disk_free_gib": 50, "cpu_threads": 4, "workers": 2,
        })

    def evaluate(self, **kwargs):
        arguments = dict(gpus=self.gpus, policy=self.policy, selector=UUID1,
                         mem_available_bytes=9 * GIB, disk_free_bytes=60 * GIB,
                         busy_uuids=set(), current_visible=None)
        arguments.update(kwargs)
        return r.evaluate_resources(**arguments)

    def test_parse_csv_converts_mib_to_bytes(self):
        self.assertEqual(self.gpus[1].free_bytes, 20 * GIB)
        self.assertEqual(self.gpus[0].index, 0)

    def test_numeric_selector_is_physical_even_when_visibility_reorders(self):
        self.assertEqual(r.select_gpu(self.gpus, "1", "1,0").uuid, UUID1)
        with self.assertRaises(ValueError):
            r.select_gpu(self.gpus, "0", "1")

    def test_reject_hidden_requested_device(self):
        for visibility in ("0", UUID0, "", "-1", "GPU-unknown"):
            with self.subTest(visibility=visibility), self.assertRaises(ValueError):
                r.select_gpu(self.gpus, UUID1, visibility)

    def test_multiple_visible_devices_are_isolated_to_one_uuid(self):
        result = self.evaluate(current_visible="0,1")
        self.assertTrue(result["resource_ready"])
        self.assertEqual(result["launch_environment"]["CUDA_VISIBLE_DEVICES"], UUID1)
        self.assertEqual(result["logical_device"], "cuda:0")

    def test_environment_is_copied_and_thread_limited(self):
        original = {"CUDA_VISIBLE_DEVICES": "0,1", "KEEP": "value"}
        before = dict(os.environ)
        environment = r.launch_environment(self.gpus[1], self.policy, original)
        self.assertEqual(original["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(dict(os.environ), before)
        self.assertEqual(environment["KEEP"], "value")
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            self.assertEqual(environment[name], "4")

    def test_reject_insufficient_available_host_memory(self):
        self.assertFalse(self.evaluate(mem_available_bytes=8 * GIB - 1)["resource_ready"])

    def test_reject_insufficient_free_gpu_memory(self):
        gpus = r.parse_gpu_csv(CSV.replace("20480", "14335"))
        self.assertFalse(self.evaluate(gpus=gpus)["resource_ready"])

    def test_reject_insufficient_disk(self):
        self.assertFalse(self.evaluate(disk_free_bytes=50 * GIB - 1)["resource_ready"])

    def test_reject_busy_compute_process_with_zero_utilization(self):
        self.assertFalse(self.evaluate(busy_uuids={UUID1})["resource_ready"])
        self.assertTrue(self.evaluate(busy_uuids={UUID0})["resource_ready"])

    def test_reject_nonzero_utilization(self):
        gpus = r.parse_gpu_csv(CSV.replace("20480, 0", "20480, 1"))
        self.assertFalse(self.evaluate(gpus=gpus)["resource_ready"])

    def test_unknown_gpu_or_process_probe_fails_closed(self):
        self.assertFalse(self.evaluate(gpus=[], gpu_error="nvidia-smi missing")["resource_ready"])
        self.assertFalse(self.evaluate(busy_uuids=None)["resource_ready"])
        self.assertFalse(self.evaluate(mem_available_bytes=None)["resource_ready"])

    def test_malformed_csv_fails_closed(self):
        for value in ("", "No devices were found", CSV.replace("20480", "N/A"),
                      CSV.replace("20480", "-1"), CSV.replace("20480", "99999"),
                      CSV.replace(", 0\n", ", nan\n"), CSV + CSV,
                      CSV.replace(UUID1, "GPU-bad")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.parse_gpu_csv(value)

    def test_select_requires_exactly_one_known_gpu(self):
        for selector in ("0,1", "", "2", "GPU-2222"):
            with self.subTest(selector=selector), self.assertRaises(ValueError):
                r.select_gpu(self.gpus, selector)

    def test_mem_available_uses_kib_not_total_or_free(self):
        self.assertEqual(r.parse_mem_available("MemTotal: 900000 kB\nMemFree: 10 kB\nMemAvailable: 12345 kB\n"), 12345 * 1024)
        for value in ("MemTotal: 900000 kB\n", "MemAvailable: 8 MB", "MemAvailable: -1 kB"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.parse_mem_available(value)

    def test_process_uuid_output_is_strict_and_empty_is_idle(self):
        self.assertEqual(r.parse_compute_process_uuids(""), set())
        self.assertEqual(r.parse_compute_process_uuids(f"{UUID1}\n{UUID1}\n"), {UUID1})
        with self.assertRaises(ValueError):
            r.parse_compute_process_uuids("N/A")

    def test_invalid_policy_rejected(self):
        for mapping in ({"cpu_threads": 0}, {"workers": -1}, {"min_gpu_free_gib": "nan"}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                r.ResourcePolicy.from_mapping(mapping)

    def test_local_profile_can_pass_without_gpu_probe(self):
        result = self.evaluate(gpus=[], selector=None, gpu_required=False)
        self.assertTrue(result["resource_ready"])
        self.assertIsNone(result["logical_device"])




if __name__ == "__main__":
    unittest.main()


class MemoryWatchdogTests(unittest.TestCase):
    MEMINFO = "MemTotal:       65000000 kB\nMemAvailable:    %d kB\n"

    def test_low_host_memory_stops_the_process(self):
        from room_reconstruction.resources import check_host_memory
        stopped = []
        check_host_memory(lambda: self.MEMINFO % (1024 * 1024), 2 * 1024 ** 3, lambda: stopped.append(True))
        self.assertEqual(stopped, [True])

    def test_enough_host_memory_lets_it_run(self):
        from room_reconstruction.resources import check_host_memory
        stopped = []
        check_host_memory(lambda: self.MEMINFO % (4 * 1024 * 1024), 2 * 1024 ** 3, lambda: stopped.append(True))
        self.assertEqual(stopped, [])
