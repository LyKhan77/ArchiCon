import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from room_reconstruction.model_merge import correspondences, merge_shared_models

FOCAL, CENTRE = 500.0, np.array([320.0, 240.0])
WORLD = np.random.default_rng(7).uniform([-2, -2, 4], [62, 2, 8], size=(300, 3))


def yaw(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


SOURCE_FRAME = np.column_stack([2.0 * yaw(30), [5.0, 1.0, 0.0]])  # source-from-true similarity


class Point2D:
    def __init__(self, xy, point3D_id):
        self.xy, self.point3D_id = np.asarray(xy, dtype=float), point3D_id

    def has_point3D(self):
        return self.point3D_id is not None


class FakeCamera:
    def img_from_cam(self, point):
        point = np.asarray(point, dtype=float)
        return None if point[2] <= 0 else FOCAL * point[:2] / point[2] + CENTRE


class FakeImage:
    def __init__(self, name, image_id, w2c, points2D, camera_id=1):
        self.name, self.image_id, self.camera_id = name, image_id, camera_id
        self.w2c, self.points2D = (None if w2c is None else np.asarray(w2c, dtype=float)), points2D

    def cam_from_world(self):
        return SimpleNamespace(matrix=lambda m=self.w2c.copy(): m)

    def reset_point3D_for_point2D(self, index):
        self.points2D[index] = Point2D(self.points2D[index].xy, None)

    def num_points2D(self):
        return len(self.points2D)


class FakeFrame:
    def __init__(self, image):
        object.__setattr__(self, 'image', image)

    def __setattr__(self, key, value):
        if key == 'rig_from_world':
            self.image.w2c = np.asarray(value.matrix(), dtype=float)
        object.__setattr__(self, key, value)


class FakeModel:
    def __init__(self, images, points):
        self.images, self.points3D, self.cameras = images, points, {1: FakeCamera()}
        self.registered = set(images)

    def reg_image_ids(self):
        return sorted(self.registered)

    def names(self):
        return {self.images[i].name: i for i in self.registered}

    def find_common_reg_image_ids(self, other):
        mine, theirs = self.names(), other.names()
        return [(mine[name], theirs[name]) for name in sorted(mine) if name in theirs]

    def transform(self, sim):
        linear, shift = sim.m[:, :3], sim.m[:, 3]
        rotation = linear / np.cbrt(np.linalg.det(linear))
        for point in self.points3D.values():
            point.xyz = linear @ point.xyz + shift
        for image in self.images.values():
            centre = -image.w2c[:, :3].T @ image.w2c[:, 3]
            turned = image.w2c[:, :3] @ rotation.T
            image.w2c = np.column_stack([turned, -turned @ (linear @ centre + shift)])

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
        return len(self.points3D)

    error = 0.5

    def compute_mean_reprojection_error(self):
        return self.error


def model(names, line=False, source=False):
    """True scene seen by every image; a source model is expressed in SOURCE_FRAME with its own point ids.

    Keypoint k is world point k with noise fixed per (image, k), so a shared image has identical keypoints in both models.
    """
    offset = 1001 if source else 1
    points = {k + offset: SimpleNamespace(xyz=xyz.copy()) for k, xyz in enumerate(WORLD)}
    images = {}
    for image_id, name in enumerate(names, start=1):
        index = int(name[1:])
        centre = np.array([index * 1.0, 0.0 if line else (index % 3) * 0.5, 0.0])
        w2c = np.column_stack([np.eye(3), -centre])
        noise = np.random.default_rng(index).normal(0, 0.5, size=(len(WORLD), 2))
        xy = FOCAL * (WORLD - centre)[:, :2] / (WORLD - centre)[:, 2:] + CENTRE + noise
        images[image_id] = FakeImage(name, image_id, w2c, [Point2D(xy[k], k + offset) for k in range(len(WORLD))])
    built = FakeModel(images, points)
    if source:
        built.transform(SimpleNamespace(m=SOURCE_FRAME))
    return built


def names(start, stop):
    return [f'f{i:03}' for i in range(start, stop)]


class MergeSharedModelsTests(unittest.TestCase):
    def fake(self, error_shift=None):
        calls = {'triangulate': [], 'ba': []}

        def adjust(reconstruction, options):
            calls['ba'].append(options)
            if error_shift is not None:
                for image in reconstruction.images.values():
                    for observation in image.points2D:
                        observation.xy = observation.xy + error_shift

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

    def test_collinear_shared_centres_now_merge(self):
        p, calls = self.fake()
        a, b = model(names(0, 20), line=True), model(names(10, 24), line=True, source=True)
        result, report = self.merge({1: a, 2: b}, p)
        self.assertEqual(list(result), [1])
        self.assertTrue(report['merged'])
        row = report['absorbed'][0]
        self.assertLessEqual(row['median_aligned_px'], row['p95_own_px'])
        self.assertGreater(row['held_out'], 3)
        self.assertAlmostEqual(row['scale'], 0.5, places=3)
        self.assertEqual(len(calls['triangulate']), 1)
        self.assertTrue(calls['triangulate'][0]['clear_points'])
        self.assertFalse(calls['triangulate'][0]['refine_intrinsics'])
        ba = calls['ba'][0]
        self.assertEqual((ba.refine_focal_length, ba.refine_principal_point, ba.refine_extra_params),
                         (False, False, False))

    def test_two_shared_images_are_enough(self):
        p, _ = self.fake()
        result, report = self.merge({1: model(names(0, 10)), 2: model(names(8, 14), source=True)}, p)
        self.assertEqual(list(result), [1])
        self.assertEqual(report['absorbed'][0]['shared_images'], 2)
        self.assertEqual(report['absorbed'][0]['added_images'], 4)

    def test_warped_source_is_rejected(self):
        p, calls = self.fake()
        b = model(names(10, 24), source=True)
        for point in b.points3D.values():
            point.xyz = point.xyz * np.array([1.3, 1.0, 1.0])
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'reprojection_residual')
        self.assertEqual(calls['triangulate'], [])

    def test_too_few_correspondences_stay_separate(self):
        p, _ = self.fake()
        b = model(names(10, 24), source=True)
        for image in b.images.values():
            image.points2D = image.points2D[:4]
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0]['reason'], 'too_few_correspondences')

    def test_no_shared_images_stay_separate(self):
        p, calls = self.fake()
        result, report = self.merge({1: model(names(0, 10)), 2: model(names(20, 30), source=True)}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertEqual(report['kept_separate'][0], dict(model_id=2, shared_images=0, reason='too_few_correspondences'))
        self.assertEqual(calls, {'triangulate': [], 'ba': []})

    def test_outlier_correspondences_are_trimmed(self):
        p, _ = self.fake()
        b = model(names(10, 24), source=True)
        for pid in list(b.points3D)[::5]:
            b.points3D[pid].xyz = b.points3D[pid].xyz + 50.0
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(list(result), [1])
        row = report['absorbed'][0]
        self.assertLess(row['inliers'], row['fit'])
        self.assertLessEqual(row['median_aligned_px'], row['p95_own_px'])

    def test_correspondences_are_deduplicated(self):
        a, b = model(names(0, 20)), model(names(10, 24), source=True)
        pairs = correspondences(a, b, a.find_common_reg_image_ids(b))
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(len(pairs), len(a.points3D))

    def test_points_behind_camera_count_as_failures(self):
        p, _ = self.fake()
        b = model(names(10, 24), source=True)
        for point in b.points3D.values():
            point.xyz = point.xyz * np.array([1, 1, -1])
        result, report = self.merge({1: model(names(0, 20)), 2: b}, p)
        self.assertEqual(sorted(result), [1, 2])
        self.assertIn(report['kept_separate'][0]['reason'], ('reprojection_residual', 'sim3_failed'))

    def test_report_states_rules_not_numbers(self):
        p, _ = self.fake()
        _, report = self.merge({1: model(names(0, 10)), 2: model(names(4, 12), source=True)}, p)
        self.assertEqual(report['thresholds'], {'rule': 'median_aligned_px <= p95_own_px',
                                                'inlier_rule': 'median + 3 * 1.4826 * MAD',
                                                'error_growth_rule': 'merged_mean_px <= input_mean_px + input_std_px'})

    def test_chain_merges_through_merged_set(self):
        p, _ = self.fake()
        a, b, c = model(names(0, 40)), model(names(30, 50), source=True), model(names(40, 60), source=True)
        result, report = self.merge({1: a, 2: b, 3: c}, p)
        self.assertEqual(list(result), [1])
        self.assertEqual([row['model_id'] for row in report['absorbed']], [2, 3])

    def test_shared_image_keeps_root_pose_once(self):
        p, _ = self.fake()
        a, b = model(names(0, 10)), model(names(2, 10), source=True)
        result, _ = self.merge({1: a, 2: b}, p)
        merged = result[1]
        rows = [merged.images[i] for i in merged.reg_image_ids() if merged.images[i].name == 'f002']
        self.assertEqual(len(rows), 1)
        np.testing.assert_allclose(rows[0].w2c, a.images[3].w2c)

    def test_absorbed_poses_land_in_root_frame(self):
        p, _ = self.fake()
        a, b = model(names(0, 10)), model(names(8, 14), source=True)
        result, _ = self.merge({1: a, 2: b}, p)
        merged = result[1]
        row = next(merged.images[i] for i in merged.reg_image_ids() if merged.images[i].name == 'f013')
        np.testing.assert_allclose(-row.w2c[:, :3].T @ row.w2c[:, 3], [13.0, 0.5, 0.0], atol=0.05)

    def test_rejected_model_keeps_its_own_coordinates(self):
        p, _ = self.fake()
        b = model(names(10, 24), source=True)
        for point in b.points3D.values():
            point.xyz = point.xyz * np.array([1.3, 1.0, 1.0])
        before = {i: image.w2c.copy() for i, image in b.images.items()}
        result, _ = self.merge({1: model(names(0, 20)), 2: b}, p)
        for i, image in result[2].images.items():
            np.testing.assert_allclose(image.w2c, before[i])

    def test_merge_within_input_noise_passes(self):
        p, _ = self.fake()
        _, report = self.merge({1: model(names(0, 10)), 2: model(names(4, 12), source=True)}, p)
        errors = report['reprojection_error_px']
        self.assertEqual(sorted(errors['before']), [1, 2])
        self.assertEqual(set(errors['before'][1]), {'mean', 'std'})
        self.assertLessEqual(errors['after'], errors['limit'])

    def test_merge_worse_than_input_noise_fails(self):
        p, _ = self.fake(error_shift=5.0)
        with self.assertRaisesRegex(ValueError, 'reprojection error'):
            self.merge({1: model(names(0, 10)), 2: model(names(4, 12), source=True)}, p)

    def test_single_model_is_untouched(self):
        p, calls = self.fake()
        only = model(names(0, 10))
        result, report = self.merge({5: only}, p)
        self.assertIs(result[5], only)
        self.assertFalse(report['merged'])
        self.assertEqual(calls, {'triangulate': [], 'ba': []})


if __name__ == '__main__':
    unittest.main()
