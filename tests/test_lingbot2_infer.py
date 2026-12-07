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

    def test_rotated_portrait_goes_in_as_512_by_288(self):
        self.assertEqual(load_script().input_size(1076, 1921, rotate=True), (512, 288))

    def test_rotation_leaves_landscape_alone(self):
        self.assertEqual(load_script().input_size(1920, 1080, rotate=True), (512, 288))


class UnrotateTests(unittest.TestCase):
    def test_poses_and_intrinsics_of_a_clockwise_rotated_input_come_back_portrait(self):
        # Same geometry as the v1 pilot test: portrait 4 x 7 frame seen rotated 90 degrees clockwise.
        height = 7
        K = np.array([[[50., 0, 1.7], [0, 60., 3.2], [0, 0, 1]]])
        angle = np.radians(15)
        R = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        w2c = np.c_[R, [.2, .1, .3]][None]
        to_rotated = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        K_rot = np.array([[[60., 0, height - 1 - 3.2], [0, 50., 1.7], [0, 0, 1]]])
        back = load_script().unrotate(dict(names=np.array(['a.jpg']), extrinsic_w2c=to_rotated @ w2c, intrinsic=K_rot),
                                      rotated_width=height)
        np.testing.assert_allclose(back['extrinsic_w2c'], w2c, atol=1e-6)
        np.testing.assert_allclose(back['intrinsic'], K, atol=1e-6)
        self.assertEqual(list(back['names']), ['a.jpg'])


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

    def test_depth_confidence_and_images_follow_the_same_frame_order(self):
        paths = [f'/f/{k}.jpg' for k in range(3)]
        groups = []
        for raw in ([2], [0, 1]):
            g = self.group(raw, 0)
            g.update(depth=np.stack([np.full((2, 3), float(k)) for k in raw]), depth_conf=np.ones((len(raw), 2, 3)),
                     images=np.stack([np.full((2, 3, 3), k, np.uint8) for k in raw]))
            groups.append(g)
        out = load_script().to_predictions(groups, paths)
        self.assertEqual([float(d[0, 0]) for d in out['depth']], [0., 1., 2.])
        self.assertEqual([int(i[0, 0, 0]) for i in out['images']], [0, 1, 2])
        self.assertEqual(out['depth_conf'].shape, (3, 2, 3))

    def test_a_missing_frame_raises(self):
        with self.assertRaises(ValueError):
            load_script().to_predictions([self.group([0, 2], 0)], ['/a.jpg', '/b.jpg', '/c.jpg'])


class StreamIndexTests(unittest.TestCase):
    def test_stream_groups_take_the_next_frame_indices(self):
        np.testing.assert_array_equal(load_script().group_indices(8, 2, 10), [8, 9])

    def test_a_stream_that_returns_more_poses_than_frames_raises(self):
        # A re-emitted frame would shift every later pose onto the previous frame's name.
        with self.assertRaises(ValueError):
            load_script().group_indices(9, 2, 10)


class AttemptTests(unittest.TestCase):
    def test_oom_ladder_is_compile_off_then_interval_two_then_stop(self):
        step = load_script().next_attempt
        self.assertEqual(step(dict(keyframe_interval=1, compile=True)), dict(keyframe_interval=1, compile=False))
        self.assertEqual(step(dict(keyframe_interval=1, compile=False)), dict(keyframe_interval=2, compile=False))
        self.assertIsNone(step(dict(keyframe_interval=2, compile=False)))


if __name__ == '__main__':
    unittest.main()
