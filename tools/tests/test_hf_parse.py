"""Offline tests for the parsing half of tools/hf_fetch.py (no network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_fetch import build_profile, detect_attention, head_dim_from_tensors  # noqa: E402

SUPPORTED = {
    "attention": ["mha", "gqa", "mqa", "mla", "hybrid"],
    "standard_attention": ["mha", "gqa", "mqa"],
    "model_types_with_golden_case": ["qwen3"],
}
SHA = "a" * 40


def header(n_kv: int, head_dim: int, hidden: int, layers: int = 2) -> dict:
    h = {"__metadata__": {"format": "pt"}}
    for i in range(layers):
        h[f"model.layers.{i}.self_attn.k_proj.weight"] = {"dtype": "BF16", "shape": [n_kv * head_dim, hidden], "data_offsets": [0, 0]}
        h[f"model.layers.{i}.mlp.up_proj.weight"] = {"dtype": "BF16", "shape": [4 * hidden, hidden], "data_offsets": [0, 0]}
    return h


class ParseTests(unittest.TestCase):
    def test_gqa_head_dim_from_config(self):
        cfg = {"model_type": "qwen3", "num_hidden_layers": 2, "hidden_size": 5120, "num_attention_heads": 64,
               "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960, "use_sliding_window": False,
               "sliding_window": None}
        rec = build_profile("Qwen/Qwen3-32B", SHA, cfg, [header(8, 128, 5120)], None, SUPPORTED)
        self.assertEqual(rec["architecture"]["attention"], "gqa")
        self.assertEqual(rec["fields"]["head_dim"]["value"], 128)
        self.assertEqual(rec["status"], "provisional")
        self.assertNotIn("sliding_window", rec["fields"])

    def test_head_dim_measured_not_inferred(self):
        # hidden/heads would give 80; the tensor says 128. The tensor wins.
        cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 5120, "num_attention_heads": 64,
               "num_key_value_heads": 8, "max_position_embeddings": 8192}
        rec = build_profile("x/y", SHA, cfg, [header(8, 128, 5120)], None, SUPPORTED)
        self.assertEqual(rec["fields"]["head_dim"]["value"], 128)

    def test_config_vs_tensor_conflict_blocks(self):
        cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 4096, "num_attention_heads": 32,
               "num_key_value_heads": 8, "head_dim": 64, "max_position_embeddings": 8192}
        rec = build_profile("x/y", SHA, cfg, [header(8, 128, 4096)], None, SUPPORTED)
        self.assertEqual(rec["status"], "candidate")

    def test_param_count_disagreement_blocks(self):
        cfg = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
               "num_key_value_heads": 4, "head_dim": 16, "max_position_embeddings": 2048}
        rec = build_profile("x/y", SHA, cfg, [header(4, 16, 64)], api_total=10, supported=SUPPORTED)
        self.assertEqual(rec["status"], "candidate")

    def test_mla_new_model_type_needs_engine_work(self):
        cfg = {"model_type": "brand_new", "num_hidden_layers": 2, "hidden_size": 1024, "num_attention_heads": 8,
               "kv_lora_rank": 512, "qk_rope_head_dim": 64, "max_position_embeddings": 4096}
        self.assertEqual(detect_attention(cfg), "mla")
        rec = build_profile("x/y", SHA, cfg, [header(8, 128, 1024)], None, SUPPORTED)
        self.assertEqual(rec["status"], "candidate")
        self.assertFalse(rec["engine_supported"])

    def test_head_dim_helper(self):
        self.assertEqual(head_dim_from_tensors([header(2, 96, 768)], 2), 96)


if __name__ == "__main__":
    unittest.main()
