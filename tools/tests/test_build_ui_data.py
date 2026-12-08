import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_ui_data import percentile  # noqa: E402


class PercentileTest(unittest.TestCase):
    def test_nearest_rank(self):
        xs = list(range(1, 11))  # 1..10
        self.assertEqual(percentile(xs, 90), 9)
        self.assertEqual(percentile(xs, 100), 10)
        self.assertEqual(percentile([0.0] * 31, 90), 0.0)
        self.assertEqual(percentile([5.0], 50), 5.0)


if __name__ == "__main__":
    unittest.main()
