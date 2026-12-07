import importlib.util
from pathlib import Path
import unittest

MB = 1024 ** 2


def load_script():
    spec = importlib.util.spec_from_file_location(
        'scaffold_tour', Path(__file__).resolve().parents[1] / 'scripts/scaffold_tour.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class DivisorBudgetTests(unittest.TestCase):
    def test_divisor_grows_under_budget_up_to_the_export_maximum(self):
        script = load_script()
        self.assertAlmostEqual(script.divisor_for_budget(450, 46 * MB), 450 * (100 / 46) ** .5 * .95)
        self.assertEqual(script.divisor_for_budget(1900, 10 * MB), 2000)

    def test_divisor_shrinks_with_size(self):
        self.assertAlmostEqual(load_script().divisor_for_budget(450, 150 * MB), 450 * (100 / 150) ** .5 * .95)

    def test_divisor_budget_floor_raises(self):
        script = load_script()
        self.assertEqual(script.divisor_for_budget(120, 400 * MB), 100)
        with self.assertRaisesRegex(ValueError, 'HTML 400 MB over budget at the minimum viewer divisor'):
            script.divisor_for_budget(100, 400 * MB)


class TourConfigTests(unittest.TestCase):
    def test_tour_has_exactly_one_component_even_when_bundle_has_more(self):
        bundle = dict(components=[dict(id='main'), dict(id='component_004')], coverage={})
        scaffold = dict(id='scaffold', source_component_ids=['main'])
        config = load_script().tour_config(dict(input_video='v.MOV'), 'job', scaffold, bundle, 700.)
        self.assertEqual([c['id'] for c in config['components']], ['scaffold'])
        self.assertNotIn('terpisah gagal', ' '.join(config['limitations']))
        self.assertEqual(config['viewer_voxel_divisor'], 700.)

    def test_path_breaks_are_named_in_the_limitations_not_hidden(self):
        bundle = dict(components=[dict(id='main')], coverage={})
        scaffold = dict(id='scaffold', source_component_ids=['main'])
        breaks = [dict(frames=['x', 'y'], numbers=[357, 358], times=[95.1, 96.0], step=1.36, bound=.57)]
        config = load_script().tour_config(dict(input_video='v.MOV'), 'job', scaffold, bundle, 700., breaks)
        self.assertIn('Jalur tidak pasti antara frame 357 dan 358 (95.1–96.0 s).', config['limitations'])
        plain = load_script().tour_config(dict(input_video='v.MOV'), 'job', scaffold, bundle, 700.)
        self.assertFalse(any('Jalur tidak pasti' in line for line in plain['limitations']))

    def test_adjacent_breaks_merge_into_one_range_and_long_lists_are_capped(self):
        bundle = dict(components=[dict(id='main')], coverage={})
        scaffold = dict(id='scaffold', source_component_ids=['main'])
        breaks = [dict(frames=['a', 'b'], numbers=[n, n + 1], times=[n / 10, (n + 1) / 10], step=1., bound=.5)
                  for n in (376, 378, 379, 380)] + [dict(frames=['c', 'd'], numbers=[n, n + 1], times=[n / 10, (n + 1) / 10],
                                                        step=1., bound=.5) for n in range(10, 60, 4)]
        lines = [l for l in load_script().tour_config(dict(input_video='v.MOV'), 'job', scaffold, bundle, 700., breaks)['limitations']
                 if 'Jalur tidak pasti' in l]
        self.assertEqual(len(lines), 1)
        self.assertIn('frame 376–381', lines[0])
        self.assertIn('dan 4 lainnya', lines[0])

    def test_low_detail_stretches_are_named_as_path_only(self):
        bundle = dict(components=[dict(id='main')], coverage={})
        scaffold = dict(id='scaffold', source_component_ids=['main'])
        config = load_script().tour_config(dict(input_video='v.MOV'), 'job', scaffold, bundle, 700., (),
                                           [dict(times=[52.3, 64.1], frames=46)])
        self.assertIn('Bagian 52.3–64.1 s tidak terekam cukup jelas: hanya jalur, tanpa geometri.', config['limitations'])


if __name__ == '__main__':
    unittest.main()
