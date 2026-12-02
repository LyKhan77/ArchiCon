import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


def load_script():
    spec = importlib.util.spec_from_file_location(
        'scaffold_scale_experiment', Path(__file__).resolve().parents[1] / 'scripts/scaffold_scale_experiment.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def make_run(base, frames):
    run = Path(base) / 'run'; run.mkdir()
    artifacts = []
    for frame_id, time in frames:
        np.savez(run / f'{frame_id}.npz', depth=np.full((4, 4), 2.0, np.float32), K=np.eye(3), w2c=np.eye(4)[:3])
        artifacts.append(dict(frame_id=frame_id, timestamp_seconds=time, file=f'{frame_id}.npz'))
    (run / 'report.json').write_text(json.dumps(dict(artifacts=artifacts)))
    return run


class LoadDepthRunTests(unittest.TestCase):
    def test_load_depth_run_orders_frames_by_time(self):
        with TemporaryDirectory() as tmp:
            run = make_run(tmp, [('f_b', 2.0), ('f_a', 1.0)])  # written out of time order
            data = load_script().load_depth_run(run)
        self.assertEqual(data['frame_ids'], ['f_a', 'f_b'])
        self.assertEqual(data['depth'].shape[0], 2)
        np.testing.assert_array_equal(data['times'], [1.0, 2.0])


if __name__ == '__main__':
    unittest.main()
