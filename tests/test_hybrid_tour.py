import unittest

from room_reconstruction import hybrid_tour

MB = 1024 ** 2


class DivisorBudgetTests(unittest.TestCase):
    def test_divisor_grows_under_budget_up_to_the_export_maximum(self):
        script = hybrid_tour
        self.assertAlmostEqual(script.divisor_for_budget(450, 46 * MB), 450 * (100 / 46) ** .5 * .95)
        self.assertEqual(script.divisor_for_budget(1900, 10 * MB), 2000)

    def test_divisor_shrinks_with_size(self):
        self.assertAlmostEqual(hybrid_tour.divisor_for_budget(450, 150 * MB), 450 * (100 / 150) ** .5 * .95)

    def test_divisor_budget_floor_raises(self):
        script = hybrid_tour
        self.assertEqual(script.divisor_for_budget(120, 400 * MB), 100)
        with self.assertRaisesRegex(ValueError, 'HTML 400 MB over budget at the minimum viewer divisor'):
            script.divisor_for_budget(100, 400 * MB)


class WorldLimitationTests(unittest.TestCase):
    def test_world_limitations_name_breaks_and_low_detail(self):
        report = dict(path=dict(breaks=[dict(numbers=[4, 5], times=[2.0, 2.5])]),
                      low_detail=dict(ranges=[dict(times=[10.0, 14.0])]))
        lines = hybrid_tour.world_limitations(report)
        self.assertEqual(lines[:4], hybrid_tour.WORLD_LINES)
        self.assertIn('Jalur tidak pasti antara frame 4 dan 5 (2.0–2.5 s).', lines)
        self.assertIn('Bagian 10.0–14.0 s tidak terekam cukup jelas: hanya jalur, tanpa geometri.', lines)

    def test_path_breaks_are_named_in_the_limitations_not_hidden(self):
        breaks = [dict(frames=['x', 'y'], numbers=[357, 358], times=[95.1, 96.0], step=1.36, bound=.57)]
        self.assertEqual(hybrid_tour.break_lines(breaks), ['Jalur tidak pasti antara frame 357 dan 358 (95.1–96.0 s).'])
        plain = hybrid_tour.world_limitations(dict(path=dict(breaks=[]), low_detail=dict(ranges=[])))
        self.assertEqual(plain, hybrid_tour.WORLD_LINES)
        self.assertFalse(any('terpisah gagal' in line for line in plain))

    def test_adjacent_breaks_merge_into_one_range_and_long_lists_are_capped(self):
        breaks = [dict(frames=['a', 'b'], numbers=[n, n + 1], times=[n / 10, (n + 1) / 10], step=1., bound=.5)
                  for n in (376, 378, 379, 380)] + [dict(frames=['c', 'd'], numbers=[n, n + 1], times=[n / 10, (n + 1) / 10],
                                                        step=1., bound=.5) for n in range(10, 60, 4)]
        lines = hybrid_tour.break_lines(breaks)
        self.assertEqual(len(lines), 1)
        self.assertIn('frame 376–381', lines[0])
        self.assertIn('dan 4 lainnya', lines[0])

    def test_low_detail_stretches_are_named_as_path_only(self):
        self.assertEqual(hybrid_tour.low_detail_lines([dict(times=[52.3, 64.1], frames=46)]),
                         ['Bagian 52.3–64.1 s tidak terekam cukup jelas: hanya jalur, tanpa geometri.'])



class ViewerBudgetTests(unittest.TestCase):
    def test_prediction_counts_base64_growth(self):
        self.assertEqual(hybrid_tour.predicted_html_bytes(300, 10), 400 + 10 + hybrid_tour.VIEWER_BYTES)

    def test_default_divisor_grows_to_the_budget_like_the_approved_tours(self):
        light = hybrid_tour.BUDGET // 2
        self.assertGreater(hybrid_tour.fitted_divisor(757, light, explicit=False), 757)

    def test_explicit_preset_divisor_only_shrinks(self):
        self.assertEqual(hybrid_tour.fitted_divisor(300, hybrid_tour.BUDGET // 2, explicit=True), 300)
        self.assertLess(hybrid_tour.fitted_divisor(650, 2 * hybrid_tour.BUDGET, explicit=True), 650)

if __name__ == '__main__':
    unittest.main()
