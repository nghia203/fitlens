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


class CompressedAttention(unittest.TestCase):
    def test_deepseek_v4_layers_sum_and_refusals(self):
        model = json.loads((CASE.parent / "formula-layer-kv-compressed-csa.json").read_text())["input"]["model"]
        layers = refmodel.layer_memory(model, 300, 2)
        self.assertEqual([l["kind"] for l in layers], ["sliding", "full", "full", "full"])
        self.assertEqual(sum(l["kv_cache_bytes"] for l in layers), refmodel.kv_cache_bytes(model, 300, 2))
        self.assertEqual(sum(l["recurrent_state_bytes"] for l in layers), refmodel.recurrent_state_bytes(model, 2))
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes({**model, "compress_ratios": [0, 4, 64, 4]}, 300)
        with self.assertRaises(refmodel.EngineError):
            refmodel.vllm_concurrency(model, 16, "bf16", 80, 0.9, 16, 1, 10, 10)

class DeviceWeights(unittest.TestCase):
    def test_devices_sum_to_whole_model(self):
        case = json.loads((CASE.parent / "formula-split-weights-cpu.json").read_text())["input"]
        model = case["model"]
        whole = refmodel.weights_bytes(refmodel.gguf_params(model), 4.5)
        for ngl, ts in ((0, [1]), (8, [1, 3]), (99, [1, 1, 1]), (5, [0, 2])):
            got = sum(refmodel.device_weights_bytes(model, d, ngl, ts, 4.5) for d in ["cpu", *range(len(ts))])
            self.assertAlmostEqual(got, whole, msg=f"ngl={ngl} ts={ts}")

    def test_missing_counts_refuse(self):
        model = {k: v for k, v in json.loads((CASE.parent / "formula-split-weights-cpu.json").read_text())["input"]["model"].items()
                 if k != "params_per_layer"}
        with self.assertRaises(refmodel.EngineError):
            refmodel.device_weights_bytes(model, 0, 8, [1, 3], 4.5)


if __name__ == "__main__":
    unittest.main()
