import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


def load_script():
    spec = importlib.util.spec_from_file_location(
        'scaffold_place_refine', Path(__file__).resolve().parents[1] / 'scripts/scaffold_place_refine.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class LingbotCentresTests(unittest.TestCase):
    def test_lingbot_centres_map_names_to_frame_ids(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            w2c = np.zeros((2, 3, 4)); w2c[:, :, :3] = np.eye(3)
            w2c[0, :, 3], w2c[1, :, 3] = [-1, -2, -3], [-4, -5, -6]  # t = -centre with R = I
            np.savez(tmp / 'predictions.npz', names=np.array(['keyframe_000000.jpg', 'keyframe_000001.jpg']),
                     extrinsic_w2c=w2c)
            (tmp / 'manifest.json').write_text(json.dumps(dict(frames=[
                dict(frame_id='source_000010', image_path='frames/keyframe_000000.jpg'),
                dict(frame_id='source_000020', image_path='frames/keyframe_000001.jpg')])))
            centres = load_script().lingbot_centres(tmp / 'predictions.npz', tmp / 'manifest.json')
        np.testing.assert_allclose(centres['source_000010'], [1, 2, 3])
        np.testing.assert_allclose(centres['source_000020'], [4, 5, 6])


if __name__ == '__main__':
    unittest.main()
