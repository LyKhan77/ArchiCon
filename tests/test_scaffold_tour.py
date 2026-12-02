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


if __name__ == '__main__':
    unittest.main()
