import importlib.util
from pathlib import Path
import unittest

import numpy as np


def load_script():
    spec = importlib.util.spec_from_file_location('lingbot2_infer', Path(__file__).resolve().parents[1] / 'scripts/lingbot2_infer.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class InputSizeTests(unittest.TestCase):
    def test_landscape_goes_in_as_512_by_288(self):
        self.assertEqual(load_script().input_size(1920, 1080), (512, 288))

    def test_portrait_goes_in_as_288_by_512(self):
        self.assertEqual(load_script().input_size(1076, 1921), (288, 512))


class AdapterTests(unittest.TestCase):
    def group(self, raw, offset):
        c2w = np.tile(np.eye(4), (len(raw), 1, 1)); c2w[:, 0, 3] = np.asarray(raw) + offset
        return dict(raw_indices=np.asarray(raw), poses_c2w=c2w, intrinsics=np.tile(np.eye(3), (len(raw), 1, 1)))

    def test_groups_are_ordered_by_raw_index_and_inverted_to_w2c(self):
        paths = [f'/f/{k:06d}.jpg' for k in range(10)]
        out = load_script().to_predictions([self.group([8, 9], 0), self.group(list(range(8)), 0)], paths)
        self.assertEqual(list(out['names']), [f'{k:06d}.jpg' for k in range(10)])
        self.assertEqual(out['extrinsic_w2c'].shape, (10, 3, 4))
        np.testing.assert_allclose(out['extrinsic_w2c'][9][:, 3], [-9, 0, 0])

    def test_a_frame_predicted_twice_keeps_one_pose(self):
        paths = [f'/f/{k}.jpg' for k in range(3)]
        out = load_script().to_predictions([self.group([0, 1, 2], 0), self.group([2], 5)], paths)
        self.assertEqual(len(out['names']), 3)
        np.testing.assert_allclose(out['extrinsic_w2c'][2][:, 3], [-2, 0, 0])

    def test_a_missing_frame_raises(self):
        with self.assertRaises(ValueError):
            load_script().to_predictions([self.group([0, 2], 0)], ['/a.jpg', '/b.jpg', '/c.jpg'])


class AttemptTests(unittest.TestCase):
    def test_oom_ladder_is_compile_off_then_interval_two_then_stop(self):
        step = load_script().next_attempt
        self.assertEqual(step(dict(keyframe_interval=1, compile=True)), dict(keyframe_interval=1, compile=False))
        self.assertEqual(step(dict(keyframe_interval=1, compile=False)), dict(keyframe_interval=2, compile=False))
        self.assertIsNone(step(dict(keyframe_interval=2, compile=False)))


if __name__ == '__main__':
    unittest.main()
