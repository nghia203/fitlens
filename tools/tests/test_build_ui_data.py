import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_ui_data  # noqa: E402
from build_ui_data import percentile  # noqa: E402


class PercentileTest(unittest.TestCase):
    def test_nearest_rank(self):
        xs = list(range(1, 11))  # 1..10
        self.assertEqual(percentile(xs, 90), 9)
        self.assertEqual(percentile(xs, 100), 10)
        self.assertEqual(percentile([0.0] * 31, 90), 0.0)
        self.assertEqual(percentile([5.0], 50), 5.0)


class Trending(unittest.TestCase):
    def test_local_build_does_not_fetch(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("urllib.request.urlopen") as get:
            self.assertEqual(build_ui_data.trending({"a/x"}), [])
            get.assert_not_called()

    def test_keeps_hub_order_and_only_shown_models(self):
        listed = [{"id": "z/not-shown"}, {"id": "b/two"}, {"id": "a/one"}]
        with mock.patch.dict(os.environ, {"FITLENS_TRENDING": "1"}), \
                mock.patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(listed).encode())):
            self.assertEqual(build_ui_data.trending({"a/one", "b/two"}), ["b/two", "a/one"])

    def test_network_error_falls_back_to_empty(self):
        with mock.patch.dict(os.environ, {"FITLENS_TRENDING": "1"}), mock.patch("urllib.request.urlopen", side_effect=OSError("down")):
            self.assertEqual(build_ui_data.trending({"a/one"}), [])


if __name__ == "__main__":
    unittest.main()
