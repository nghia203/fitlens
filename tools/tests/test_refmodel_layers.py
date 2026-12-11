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


class SharedIndexer(unittest.TestCase):
    def test_shared_indexer_and_kv_source_layers(self):
        m = {"attention": "mla", "num_hidden_layers": 3, "kv_lora_rank": 6, "qk_rope_head_dim": 2, "index_head_dim": 4,
             "layer_types": ["indexed_attention"] * 3, "indexer_types": ["full", "shared", "full"], "kv_source_layers": [0, 1, 0]}
        self.assertEqual([l["kv_cache_bytes"] for l in refmodel.layer_memory(m, 10)], [240, 160, 80])
        for key in ("indexer_types", "kv_source_layers"):
            with self.assertRaises(refmodel.EngineError):
                refmodel.layer_memory({**m, key: m[key][:1]}, 10)


class CompressedAttention(unittest.TestCase):
    def test_deepseek_v4_layers_sum_and_refusals(self):
        model = json.loads((CASE.parent / "formula-layer-kv-compressed-csa.json").read_text())["input"]["model"]
        layers = refmodel.layer_memory(model, 300, 2, "f16", None, 512)
        self.assertEqual([l["kind"] for l in layers], ["sliding", "full", "full", "full"])
        self.assertEqual(sum(l["kv_cache_bytes"] for l in layers), refmodel.kv_cache_bytes(model, 300, 2, "f16", None, 512))
        self.assertEqual(sum(l["recurrent_state_bytes"] for l in layers), refmodel.recurrent_state_bytes(model, 2))
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes({**model, "compress_ratios": [0, 4, 64, 4]}, 300, 1, "f16", None, 512)
        with self.assertRaises(refmodel.EngineError):
            refmodel.vllm_concurrency(model, 16, "bf16", 80, 0.9, 16, 1, 10, 10)

    def test_deepseek_v41_sources_own_compressed_cells(self):
        model = json.loads((CASE.parent / "formula-deepseek-v41-flash-llamacpp-f16-32k.json").read_text())["input"]["model"]
        layers = refmodel.layer_memory(model, 32768, 1, "f16", None, 512)
        raw = 768 * 512 * 2
        self.assertEqual(layers[3]["kv_cache_bytes"], raw)  # reads layer 2's cache
        self.assertEqual(layers[2]["kv_cache_bytes"], raw + 16384 * 640 * 2)
        self.assertEqual(layers[20]["kv_cache_bytes"], raw + 32768 * 640 * 2)
        self.assertEqual([l["index"] for l in layers if l["recurrent_state_bytes"]], [2, 8, 14, 20])
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes({**model, "kv_source_layer_ids": [8, 14, 20]}, 300, 1, "f16", None, 512)
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes({**model, "compress_ratios": [0, 0, 4] + model["compress_ratios"][3:]}, 300, 1, "f16", None, 512)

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


class SwaPadding(unittest.TestCase):
    """llama.cpp llama_kv_cache_iswa: with n_ubatch, sliding layers hold GGML_PAD(min(T*S, W*S + n_ubatch), 256) cells."""

    def test_golden_measured_cells(self):
        golden = CASE.parent
        for name, cells in (("formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k", 768),
                            ("formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k-x4-unified", 1024),
                            ("formula-gpt-oss-120b-swa-llamacpp-ub2048-f16-128k", 2304),
                            ("formula-gemma4-31b-swa-llamacpp-ub1024-q4-0-128k", 2048)):
            inp = json.loads((golden / f"{name}.json").read_text())["input"]
            layers = refmodel.layer_memory(inp["model"], inp["context_tokens"], inp["sequences"], inp["kv_dtype"], None, inp["n_ubatch"])
            sliding = [l for l in layers if l["kind"] == "sliding"]
            self.assertEqual({l["tokens_cached"] * inp["sequences"] for l in sliding}, {cells}, name)

    def test_absent_n_ubatch_keeps_idealised_window(self):
        model = json.loads((CASE.parent / "formula-gpt-oss-20b-swa-f16-32k.json").read_text())["input"]["model"]
        self.assertEqual(refmodel.kv_cache_bytes(model, 32768), 808452096)
        self.assertEqual(refmodel.layer_memory(model, 100, 1, "f16", None, 512)[0]["tokens_cached"], 256)
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes(model, 4096, 1, "f16", None, 0)

    def test_compressed_needs_n_ubatch(self):
        model = json.loads((CASE.parent / "formula-layer-kv-compressed-csa.json").read_text())["input"]["model"]
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes(model, 300, 2)


class Mamba2(unittest.TestCase):
    MODEL = {"attention": "hybrid", "num_hidden_layers": 4, "num_key_value_heads": 1, "head_dim": 4,
             "layer_types": ["mamba", "moe", "attention", "mlp"],
             "mamba_num_heads": 2, "mamba_head_dim": 4, "ssm_state_size": 2, "conv_kernel": 3, "n_groups": 1}

    def test_state_and_ffn_layers(self):
        # d_inner 8; conv 2 * (8 + 2 * 1 * 2) = 24; ssm 2 * 8 = 16; 40 * 4 B = 160 B per sequence
        layers = refmodel.layer_memory(self.MODEL, 10, 3)
        self.assertEqual([l["kind"] for l in layers], ["linear", "ffn", "full", "ffn"])
        self.assertEqual([l["recurrent_state_bytes"] for l in layers], [480, 0, 0, 0])
        self.assertEqual(refmodel.recurrent_state_bytes(self.MODEL, 3), 480)
        self.assertEqual(refmodel.kv_cache_bytes(self.MODEL, 10, 3), 2 * 4 * 2 * 10 * 3)

    def test_missing_sizes_and_types(self):
        no_groups = {k: v for k, v in self.MODEL.items() if k != "n_groups"}
        self.assertIsNone(refmodel.layer_memory(no_groups, 10)[0]["recurrent_state_bytes"])
        with self.assertRaises(refmodel.EngineError):
            refmodel.recurrent_state_bytes(no_groups)
        with self.assertRaises(refmodel.EngineError):
            refmodel.kv_cache_bytes({k: v for k, v in self.MODEL.items() if k != "layer_types"}, 10)
