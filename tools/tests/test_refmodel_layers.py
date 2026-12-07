"""refmodel.layer_memory: per-layer split must sum to the totals."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import refmodel  # noqa: E402

CASE = Path(__file__).resolve().parents[2] / "data" / "golden" / "formula-layer-kv-sliding-indexer.json"


class LayerMemory(unittest.TestCase):
    def test_sums_match_totals(self):
        model = json.loads(CASE.read_text())["input"]["model"]
        for dtype, idx in (("f16", None), ("q8_0", "fp8_block128")):
            layers = refmodel.layer_memory(model, 2048, 2, dtype, idx)
            self.assertEqual([l["kind"] for l in layers], ["linear", "sliding", "full", "linear"])
            self.assertAlmostEqual(sum(l["kv_cache_bytes"] for l in layers), refmodel.kv_cache_bytes(model, 2048, 2, dtype, idx))
            self.assertAlmostEqual(sum(l["recurrent_state_bytes"] for l in layers), refmodel.recurrent_state_bytes(model, 2))

    def test_missing_deltanet_sizes_give_none(self):
        model = dict(json.loads(CASE.read_text())["input"]["model"])
        del model["linear_conv_kernel_dim"]
        layers = refmodel.layer_memory(model, 2048, 2)
        self.assertIsNone(layers[0]["recurrent_state_bytes"])
        self.assertEqual(layers[2]["recurrent_state_bytes"], 0.0)


if __name__ == "__main__":
    unittest.main()
