import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from room_reconstruction import helper_frames


def database(path, images, matches):
    with sqlite3.connect(path) as con:
        con.execute('CREATE TABLE images (image_id INTEGER, name TEXT)')
        con.execute('CREATE TABLE cameras (camera_id INTEGER)')
        con.execute('CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)')
        con.executemany('INSERT INTO images VALUES (?, ?)', images)
        con.executemany('INSERT INTO two_view_geometries VALUES (?, ?)',
                        [(min(a, b) * 2147483647 + max(a, b), n) for a, b, n in matches])
        con.execute('INSERT INTO cameras VALUES (7)')
    con.close()
    return path


class WeakPairTests(unittest.TestCase):
    def test_neighbours_sharing_too_few_verified_points_are_weak(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Image ids are not in time order; b-c were never matched; a-c is not a neighbour pair.
            db = database(Path(tmp) / 'db', [(3, 'a'), (1, 'b'), (2, 'c'), (4, 'd')], [(3, 1, 100), (3, 2, 5), (2, 4, 99)])
            self.assertEqual(helper_frames.weak_pairs(db, ['a', 'b', 'c', 'd'], 100), [1, 2])

    def test_shared_camera_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = database(Path(tmp) / 'db', [], [])
            self.assertEqual(helper_frames.shared_camera(db), 7)


class ExtractTests(unittest.TestCase):
    def test_helpers_fill_weak_gaps_and_sort_between_their_keyframes(self):
        frames = [dict(image_path=f'frames/keyframe_00000{k}.jpg', timestamp_seconds=t) for k, t in enumerate((1., 1.5, 2., 2.1))]
        seeks = []
        def ffmpeg(command, **kwargs):
            seeks.append(float(command[command.index('-ss') + 1])); Path(command[-1]).write_bytes(b'jpg')
            return subprocess.CompletedProcess(command, 0, '', '')
        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, 'run', side_effect=ffmpeg):
            names = helper_frames.extract_helpers(Path('v.mov'), frames, [0, 2], 8, Path(tmp))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), names)
        self.assertEqual(seeks, [1.1, 1.2, 1.3, 1.4])  # 0.5 s at 8 fps; 0.1 s is too short for a helper
        self.assertTrue(all('keyframe_000000.jpg' < n < 'keyframe_000001.jpg' for n in names))

    def test_a_frame_the_video_cannot_give_is_an_error(self):
        frames = [dict(image_path=f'f{k}.jpg', timestamp_seconds=float(k)) for k in range(2)]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            with self.assertRaisesRegex(ValueError, 'helper frame'):
                helper_frames.extract_helpers(Path('v.mov'), frames, [0], 4, Path(tmp))


class DropTests(unittest.TestCase):
    def model(self, names):
        model = SimpleNamespace(images={k: SimpleNamespace(name=n, frame_id=k + 50) for k, n in enumerate(names)})
        model.registered = set(model.images)
        model.reg_image_ids = lambda: sorted(model.registered)
        model.deregister_frame = lambda frame: model.registered.discard(frame - 50)
        return model

    def test_helpers_leave_every_model_and_models_without_enough_keyframes_go(self):
        helper = 'keyframe_000000' + helper_frames.MARK + '01.jpg'
        models = {4: self.model(['a.jpg', helper, 'b.jpg', 'c.jpg']), 5: self.model([helper, 'd.jpg'])}
        kept = helper_frames.drop_helpers(models, 3)
        self.assertEqual(list(kept), [4])
        self.assertEqual(kept[4].reg_image_ids(), [0, 2, 3])


if __name__ == '__main__':
    unittest.main()
