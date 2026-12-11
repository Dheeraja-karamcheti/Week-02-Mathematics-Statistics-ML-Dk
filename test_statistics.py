import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from study_time_statistics import descriptive_statistics, safe_correlation, gradient_descent, dot_product

class WeekTwoTests(unittest.TestCase):
    def test_descriptive_statistics(self):
        result = descriptive_statistics([1, 2, 3, 4])
        self.assertAlmostEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["median"], 2.5)
        self.assertAlmostEqual(result["population_variance"], 1.25)
        self.assertAlmostEqual(result["sample_variance"], 5 / 3)

    def test_dot_product(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32.0)

    def test_constant_vector_correlation(self):
        self.assertIsNone(safe_correlation([5, 5, 5], [1, 2, 3]))

    def test_gradient_descent_reduces_loss(self):
        losses, final_loss = gradient_descent([1, 2, 3, 4], [2, 4, 6, 8], 0.1, 200)
        self.assertLess(final_loss, losses[0])
        self.assertLess(final_loss, 0.01)

if __name__ == "__main__":
    unittest.main()
