import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from balance_metrics import balance_score, worst_domain_accuracy


class BalanceMetricTests(unittest.TestCase):
    def test_equal_domains(self):
        self.assertAlmostEqual(balance_score(80.0, 80.0), 80.0)
        self.assertAlmostEqual(worst_domain_accuracy(80.0, 80.0), 80.0)

    def test_imbalanced_domains(self):
        self.assertAlmostEqual(balance_score(95.0, 65.0), 77.1875)
        self.assertAlmostEqual(worst_domain_accuracy(95.0, 65.0), 65.0)

    def test_symmetry_and_zero(self):
        self.assertAlmostEqual(balance_score(90.0, 50.0), balance_score(50.0, 90.0))
        self.assertEqual(balance_score(0.0, 0.0), 0.0)

    def test_negative_accuracy_rejected(self):
        with self.assertRaises(ValueError):
            balance_score(-1.0, 50.0)
        with self.assertRaises(ValueError):
            worst_domain_accuracy(50.0, -1.0)


if __name__ == "__main__":
    unittest.main()
