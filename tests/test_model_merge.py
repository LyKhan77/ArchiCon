import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from room_reconstruction.model_merge import merge_shared_models


class FakeImage:
    def __init__(self, name, image_id, center=None, points2D=None, camera_id=1):
        self.name, self.image_id, self.camera_id = name, image_id, camera_id
        self.points2D = points2D if points2D is not None else [0, 1, 2]
        self.center = None if center is None else np.asarray(center, dtype=float)
        self.reset = []

    def projection_center(self):
        return self.center.copy()

    def cam_from_world(self):
        return SimpleNamespace(matrix=lambda c=self.center.copy(): np.column_stack([np.eye(3), -c]))

    def reset_point3D_for_point2D(self, index):
        self.reset.append(index)

    def num_points2D(self):
        return len(self.points2D)


class FakeFrame:
    def __init__(self, image):
        object.__setattr__(self, 'image', image)

    def __setattr__(self, key, value):
        if key == 'rig_from_world':
            self.image.center = -np.asarray(value.matrix(), dtype=float)[:, 3]
        object.__setattr__(self, key, value)


class FakeModel:
    def __init__(self, centers):
        self.images = {i + 1: FakeImage(name, i + 1, center) for i, (name, center) in enumerate(centers.items())}
        self.registered = set(self.images)

    def reg_image_ids(self):
        return sorted(self.registered)

    def names(self):
        return {self.images[i].name: i for i in self.registered}

    def find_common_reg_image_ids(self, other):
        mine, theirs = self.names(), other.names()
        return [(mine[name], theirs[name]) for name in sorted(mine) if name in theirs]

    def transform(self, sim):
        for image in self.images.values():
            image.center = sim.m[:, :3] @ image.center + sim.m[:, 3]

    def add_image_with_trivial_frame(self, image):
        image.image_id = max(self.images) + 1 if image.image_id in self.images else image.image_id
        self.images[image.image_id] = image

    def frame(self, frame_id):
        return FakeFrame(self.images[frame_id])

    def register_frame(self, frame_id):
        self.registered.add(frame_id)

    def num_reg_images(self):
        return len(self.registered)

    def num_points3D(self):
        return 99

    error = 0.5

    def compute_mean_reprojection_error(self):
        return self.error


def model(names, offset=(0, 0, 0), scramble=False, line=False):
    centers = {}
    for name in names:
        index = int(name[1:])
        point = np.array([index * 1.0, 0 if line else (index % 3) * 0.5, 0 if line else (index % 5) * 0.25])
        point = point + np.asarray(offset)
        if scramble:
            point = point + np.array([0, (index % 2) * 1.0, 0])
        centers[name] = point
    return FakeModel(centers)


def names(start, stop):
    return [f'f{i:03}' for i in range(start, stop)]


class MergeSharedModelsTests(unittest.TestCase):
    def fake(self, error_after=None):
        calls = {'triangulate': [], 'ba': []}

        def adjust(reconstruction, options):
            calls['ba'].append(options)
            if error_after is not None:
                reconstruction.error = error_after

        def triangulate(reconstruction, database_path, image_path, output_path, **kwargs):
            calls['triangulate'].append(dict(kwargs, database_path=database_path, output_path=output_path))
            return reconstruction

        options = lambda: SimpleNamespace()
        p = SimpleNamespace(Sim3d=lambda matrix: SimpleNamespace(m=np.asarray(matrix, dtype=float)),
            triangulate_points=triangulate, bundle_adjustment=adjust,
            IncrementalPipelineOptions=options, BundleAdjustmentOptions=options,
            Image=lambda name, points2D, camera_id, image_id: FakeImage(name, image_id, None, list(points2D), camera_id))
        return p, calls

    def merge(self, models, p, frozen=True):
        return merge_shared_models(p, models, Path('db'), Path('images'), Path('out'), threads=4,
                                   frozen_intrinsics=frozen)

    def test_two_models_sharing_six_images_merge_into_root(self):
        p, calls = self.fake()
        a, b = model(names(0, 10)), model(names(4, 12), offset=(5, 0, 0))
        result, report = self.merge({3: a, 7: b}, p)
        self.assertEqual(list(result), [3])
        self.assertEqual(len({result[3].images[i].name for i in result[3].reg_image_ids()}), 12)
        self.assertTrue(report['merged'])
        self.assertEqual(report['root_model_id'], 3)
        self.assertEqual(report['absorbed'][0]['shared_images'], 6)
        self.assertEqual(report['absorbed'][0]['added_images'], 2)
        self.assertEqual(len(calls['triangulate']), 1)
        self.assertTrue(calls['triangulate'][0]['clear_points'])
        self.assertFalse(calls['triangulate'][0]['refine_intrinsics'])
        ba = calls['ba'][0]
        self.assertEqual((ba.refine_focal_length, ba.refine_principal_point, ba.refine_extra_params),
                         (False, False, False))

    def test_five_shared_images_stay_separate(self):
        p, calls = self.fake()
        result, report = self.merge({1: model(names(0, 10)), 2: model(names(5, 12))}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertFalse(report['merged'])
        self.assertEqual(report['kept_separate'][0]['reason'], 'too_few_shared')
        self.assertEqual(calls, {'triangulate': [], 'ba': []})

    def test_chain_merges_through_merged_set(self):
        p, _ = self.fake()
        a, b, c = model(names(0, 40)), model(names(30, 50)), model(names(40, 60))
        result, report = self.merge({1: a, 2: b, 3: c}, p)
        self.assertEqual(list(result), [1])
        self.assertEqual([row['model_id'] for row in report['absorbed']], [2, 3])

    def test_shared_image_keeps_root_pose_once(self):
        p, _ = self.fake()
        a, b = model(names(0, 10)), model(names(2, 10), offset=(0, 9, 0))
        b.images[1].center = b.images[1].center + 0.001
        result, _ = self.merge({1: a, 2: b}, p)
        merged = result[1]
        rows = [merged.images[i] for i in merged.reg_image_ids() if merged.images[i].name == 'f002']
        self.assertEqual(len(rows), 1)
        np.testing.assert_allclose(rows[0].center, a.images[3].center)

    def test_inconsistent_shared_centres_stay_separate(self):
        p, calls = self.fake()
        result, report = self.merge({1: model(names(0, 20)), 2: model(names(10, 24), scramble=True)}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'center_residual')
        self.assertEqual(calls['triangulate'], [])

    def test_collinear_shared_centres_stay_separate(self):
        p, calls = self.fake()
        result, report = self.merge({1: model(names(0, 20), line=True), 2: model(names(10, 24), line=True)}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'sim3_failed')
        self.assertEqual(calls['triangulate'], [])

    def test_coincident_shared_centres_stay_separate(self):
        p, _ = self.fake()
        b = model(names(10, 24))
        for image in b.images.values():
            image.center = np.array([3.0, 3.0, 3.0]) + image.image_id * 1e-9
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'sim3_failed')

    def test_rejected_model_keeps_its_own_coordinates(self):
        p, _ = self.fake()
        b = model(names(10, 24), scramble=True)
        before = {i: image.center.copy() for i, image in b.images.items()}
        result, _ = self.merge({1: model(names(0, 20)), 2: b}, p)
        for i, image in result[2].images.items():
            np.testing.assert_allclose(image.center, before[i])

    def test_rotated_shared_poses_stay_separate(self):
        p, _ = self.fake()
        b = model(names(10, 24))
        turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
        for image in b.images.values():
            image.cam_from_world = lambda c=image.center.copy(): SimpleNamespace(
                matrix=lambda: np.column_stack([turn, -turn @ c]))
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'orientation_residual')

    def test_merge_worse_than_inputs_fails(self):
        p, _ = self.fake(error_after=2.0)
        with self.assertRaisesRegex(ValueError, 'reprojection error'):
            self.merge({1: model(names(0, 10)), 2: model(names(4, 12), offset=(5, 0, 0))}, p)

    def test_single_model_is_untouched(self):
        p, calls = self.fake()
        only = model(names(0, 10))
        result, report = self.merge({5: only}, p)
        self.assertIs(result[5], only)
        self.assertFalse(report['merged'])
        self.assertEqual(calls, {'triangulate': [], 'ba': []})

    def test_group_outside_root_stays_separate(self):
        p, calls = self.fake()
        a, b, c = model(names(0, 30)), model(names(28, 38)), model(names(30, 40))
        result, report = self.merge({1: a, 2: b, 3: c}, p)
        self.assertEqual(sorted(result), [1, 2, 3])
        self.assertEqual(sorted((row['model_id'], row['reason']) for row in report['kept_separate']),
                         [(2, 'too_few_shared'), (3, 'too_few_shared')])
        self.assertEqual(calls['triangulate'], [])


if __name__ == '__main__':
    unittest.main()
