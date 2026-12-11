"""Offline tests for tools/verify_hf.py (the script that re-checks model profiles without an LLM)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verify_hf import compare, count_parameters, extract, quant_format, tensor_group, tensor_param_count  # noqa: E402

CFG = {"model_type": "qwen3_moe", "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
       "num_key_value_heads": 2, "max_position_embeddings": 2048, "num_experts": 4, "num_experts_per_tok": 1}


def t(dtype, *shape):
    return {"dtype": dtype, "shape": list(shape)}


HEADERS = [{
    "model.layers.0.self_attn.k_proj.weight": t("BF16", 32, 64),          # 2 kv heads x head_dim 16
    "model.layers.0.mlp.gate.weight": t("BF16", 4, 64),                   # router: always active
    **{f"model.layers.0.mlp.experts.{e}.up_proj.weight": t("BF16", 10, 10) for e in range(4)},
    "vision_tower.layers.0.attention.k_proj.weight": t("BF16", 1024, 64),  # must not drive head_dim
}]


def record(**values):
    return {"architecture": {"model_type": "qwen3_moe", "attention": "gqa"},
            "fields": {k: {"value": v, "status": "provisional", "method": "file_metadata"} for k, v in values.items()}}


class Extract(unittest.TestCase):
    def test_head_dim_measured_from_language_layers_only(self):
        values, arch, issues = extract(CFG, HEADERS)
        self.assertEqual(values["head_dim"], 16)
        self.assertEqual(arch, {"model_type": "qwen3_moe", "attention": "gqa"})
        self.assertEqual(issues, [])

    def test_deepseek_v41_kv_sources_and_attention(self):
        cfg = {"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text", "num_hidden_layers": 1,
               "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "compress_ratios": [2, 0],
               "kv_source_layer_ids": [0]}}
        values, arch, _ = extract(cfg, [])
        self.assertEqual(values["kv_source_layer_ids"], [0])
        self.assertEqual(arch, {"model_type": "deepseek_v41_text", "attention": "compressed"})

    def test_glm5_next_kda_and_kpool(self):
        cfg = {"model_type": "glm5_next", "text_config": {"model_type": "glm5_next_text", "num_hidden_layers": 1,
               "num_attention_heads": 64, "num_key_value_heads": 64, "head_dim": 0, "kv_lora_rank": 512,
               "qk_rope_head_dim": 0, "index_head_dim": 128, "index_kpool": 4,
               "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4}}}
        values, _, issues = extract(cfg, [])
        self.assertNotIn("head_dim", values)
        self.assertEqual(values["index_kpool"], 4)
        self.assertEqual((values["linear_num_key_heads"], values["linear_value_head_dim"], values["linear_conv_kernel_dim"]), (64, 128, 4))

    def test_kimi_layers_and_mistral_native_names(self):
        cfg = {"model_type": "kimi_linear", "num_hidden_layers": 2, "num_attention_heads": 4, "kv_lora_rank": 8, "num_experts_per_token": 2,
               "linear_attn_config": {"num_heads": 4, "head_dim": 16, "short_conv_kernel_size": 4, "kda_layers": [1], "full_attn_layers": [2]},
               "dsa_config": {"dsa_layers": [2], "index_head_dim": 128}}
        values, _, issues = extract(cfg, [])
        self.assertEqual(values["layer_types"], ["linear_attention", "full_attention"])
        self.assertEqual((values["index_head_dim"], values["num_experts_per_tok"], issues), (128, 2, []))
        cfg = {"model_type": "mistral_large4_text", "num_hidden_layers": 1, "num_attention_heads": 1, "kv_lora_rank": 8, "head_dim": 64,
               "indexer_types": ["shared"], "kv_source_layers": [0]}
        h = {"tok_embeddings.weight": t("BF16", 10, 2), "norm.weight": t("BF16", 2), "output.weight": t("BF16", 10, 2), "lerope.alpha": t("BF16", 4),
             "layers.0.attention.indexer.wk.weight": t("BF16", 2, 2), "vision_encoder.transformer.layers.0.attention.wk.weight": t("BF16", 3, 3),
             "patch_merger.merging_layer.weight": t("BF16", 5), "mtp_dspark.backbone.layers.0.attention.wo.weight": t("BF16", 7)}
        values, _, issues = extract(cfg, [h])
        self.assertEqual(issues, [])
        self.assertEqual([values[k] for k in ("indexer_types", "kv_source_layers", "params_language", "params_mtp", "params_per_layer",
                          "params_embedding", "params_output")], [["shared"], [0], 50, 7, [8], 20, 22])

    def test_qwen4_qsa_indexer_keys(self):
        cfg = {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 1,
               "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "indexer_head_dim": 128,
               "indexer_compress_ratio": 4}}
        values, _, _ = extract(cfg, [])
        self.assertEqual((values["index_head_dim"], values["indexer_compress_ratio"]), (128, 4))

    def test_moe_active_params(self):
        values, _, _ = extract(CFG, HEADERS)
        total = 32 * 64 + 4 * 64 + 400 + 1024 * 64
        self.assertEqual(values["params_total"], total)
        self.assertEqual(values["params_active"], total - 1024 * 64 - 400 + 100)  # the vision tower is not read per token

    def test_mxfp4_counts_like_the_hub(self):
        total, _, unknown, _ = count_parameters([{"a.experts.down_proj_blocks": t("U8", 2, 3, 16),
                                                "a.experts.down_proj_scales": t("U8", 2, 3)}])
        self.assertEqual((total, unknown), (2 * 96, []))

    def test_language_params_exclude_vision_and_mtp(self):
        cfg = {"text_config": dict(CFG, linear_num_value_heads=4)}
        h = [{"model.language_model.layers.0.self_attn.k_proj.weight": t("BF16", 32, 64),
              "model.visual.blocks.0.attn.qkv.weight": t("BF16", 10, 10),
              "mtp.fc.weight": t("BF16", 5, 10)}]
        values, _, _ = extract(cfg, h)
        self.assertEqual((values["params_total"], values["params_language"], values["params_mtp"]), (2048 + 150, 2048, 50))
        self.assertEqual(values["linear_num_value_heads"], 4)

    def test_deepseek_v41_engram_and_root_vision(self):
        cfg = {"model_type": "deepseek_v41", "text_config": {"model_type": "deepseek_v41_text", "num_hidden_layers": 1,
               "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "n_routed_experts": 2,
               "num_experts_per_tok": 1}}
        h = [{"embed.weight": t("BF16", 10, 4), "head.weight": t("BF16", 10, 4), "norm.weight": t("BF16", 4),
              "layers.0.ffn.experts.0.w1.weight": t("BF16", 8), "layers.0.ffn.experts.1.w1.weight": t("BF16", 8),
              "layers.0.engram.embed.weight": t("BF16", 500), "vision.norm.weight": t("BF16", 3),
              "aligner.w1.bias": t("BF16", 2), "image_end": t("BF16", 4), "mtp.0.norm.weight": t("BF16", 6)}]
        values, _, _ = extract(cfg, h)
        self.assertEqual(values["params_language"], 40 + 40 + 4 + 16)
        self.assertEqual((values["params_per_layer"], values["params_embedding"], values["params_output"]), ([16], 40, 44))
        self.assertEqual(values["params_active"], values["params_language"] - 8)  # no vision, mtp or Engram table

    def test_params_by_llama_cpp_placement(self):
        cfg = {"tie_word_embeddings": False, "text_config": dict(CFG, num_hidden_layers=2)}
        h = [{"model.language_model.embed_tokens.weight": t("BF16", 10, 4), "lm_head.weight": t("BF16", 10, 4),
              "model.language_model.norm.weight": t("BF16", 4),
              "model.language_model.layers.0.self_attn.k_proj.weight": t("BF16", 32, 64),
              "model.language_model.layers.1.mlp.up_proj.weight": t("BF16", 3, 3),
              "model.visual.blocks.0.attn.qkv.weight": t("BF16", 10, 10), "mtp.fc.weight": t("BF16", 5, 10)}]
        values, _, _ = extract(cfg, h)
        self.assertEqual((values["params_per_layer"], values["params_embedding"], values["params_output"]), ([2048, 9], 40, 44))
        self.assertIs(values["tie_word_embeddings"], False)
        h[0]["model.rotary_emb.weight"] = t("BF16", 3)  # unknown placement: not recomputed
        self.assertNotIn("params_per_layer", extract(cfg, h)[0])
        del h[0]["model.rotary_emb.weight"]
        # Gemma 4 Per-Layer Embeddings: table with the embedding (CPU), projection and norm on layer 0.
        h[0].update({"model.language_model.embed_tokens_per_layer.weight": t("BF16", 10, 6),
                     "model.language_model.per_layer_model_projection.weight": t("BF16", 6, 4),
                     "model.language_model.per_layer_projection_norm.weight": t("BF16", 3)})
        values, _, _ = extract(cfg, h)
        self.assertEqual((values["params_per_layer"], values["params_embedding"], values["params_embedding_per_layer"]),
                         ([2048 + 24 + 3, 9], 40, 60))
        h[0]["model.rotary_emb.weight"] = t("BF16", 3)
        self.assertNotIn("params_per_layer", extract(cfg, h)[0])

    def test_text_only_has_no_params_language(self):
        values, _, _ = extract(CFG, [{"model.layers.0.self_attn.k_proj.weight": t("BF16", 32, 64)}])
        self.assertNotIn("params_language", values)

    def test_compressed_tensors_pack_quantized(self):
        q = quant_format({"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                                  "config_groups": {"g": {"weights": {"num_bits": 4}}}}})
        self.assertEqual(q, ("pack-quantized", 4))
        self.assertEqual(tensor_param_count("a.weight_packed", "I32", [2560, 1280], q), 2560 * 10240)
        for leaf in ("weight_scale", "weight_shape", "weight_zero_point"):
            self.assertEqual(tensor_param_count(f"a.{leaf}", "BF16", [3, 3], q), 0)
        self.assertIsNone(tensor_param_count("a.weight_packed", "I32", [2, 2], ("pack-quantized", None)))

    def test_nvfp4_and_awq_count_like_the_hub(self):
        # Shapes and dtypes as in nvidia/Qwen3.6-35B-A3B-NVFP4 and Qwen/Qwen3-14B-AWQ; Hub per-dtype counts agree.
        nv = [{"a.weight": t("U8", 8, 4), "a.weight_scale": t("F8_E4M3", 8, 1), "a.weight_scale_2": t("F32"),
               "a.input_scale": t("F32"), "b.weight": t("F8_E4M3", 8, 8), "b.weight_scale": t("F32"), "c.weight": t("BF16", 3)}]
        self.assertEqual(count_parameters(nv, ("modelopt", None))[0], 64 + 64 + 3)
        awq = [{"a.qweight": t("I32", 8, 2), "a.qzeros": t("I32", 1, 2), "a.scales": t("BF16", 1, 16), "e.weight": t("BF16", 5)}]
        self.assertEqual(count_parameters(awq, ("awq", 4))[0], 128 + 5)
        self.assertEqual(len(count_parameters(awq, ("bitsandbytes", 4))[2]), 2)  # other formats stay unknown
        self.assertEqual(count_parameters(nv, ("modelopt_mixed", None))[0], 64 + 64 + 3)
        gptq = [{"a.qweight": t("I32", 2, 8), "a.qzeros": t("I32", 1, 1), "a.scales": t("F16", 1, 8), "a.g_idx": t("I32", 16)}]
        self.assertEqual(count_parameters(gptq, ("gptq", 4))[0], 128)
        q = quant_format({"quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}})
        fp4 = [{"a.weight_packed": t("U8", 4, 8), "a.weight_scale": t("U8", 4, 1), "a.weight_global_scale": t("F32", 1)}]
        self.assertEqual(count_parameters(fp4, q)[0], 64)
        from verify_hf import measured_head_dim
        packed = [{"model.layers.0.self_attn.k_proj.weight_packed": t("U8", 1024, 2048)}]  # granite-4.2-8b-nvfp4
        self.assertEqual(measured_head_dim(packed, 32, 8), 128)
        omni = [{"sound_encoder.encoder.layers.0.self_attn.k_proj.weight": t("BF16", 1024, 1024)}]
        self.assertIsNone(measured_head_dim(omni, 32, 2))

    def test_deepseek_v4_fp4_experts_count_like_the_hub(self):
        # deepseek-ai/DeepSeek-V4-Flash: I8 expert weight [out, in/2] = 2 FP4 per byte, F8_E8M0 .scale per 32 values;
        # FP8 dense weight with F8_E8M0 block .scale. Hub: I8 counted x2, no E8M0 entry.
        cfg = {"expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}
        self.assertEqual(quant_format(cfg), ("fp8+fp4", 4))
        h = [{"l.ffn.experts.0.w1.weight": t("I8", 8, 32), "l.ffn.experts.0.w1.scale": t("F8_E8M0", 8, 2),
              "l.attn.wkv.weight": t("F8_E4M3", 4, 64), "l.attn.wkv.scale": t("F8_E8M0", 1, 1), "n.weight": t("BF16", 3)}]
        self.assertEqual(count_parameters(h, quant_format(cfg))[0], 512 + 256 + 3)

    def test_head_dim_ignores_linear_attention_k_proj(self):
        # olmicro layer 0 is linear_attention: its k_proj is key_dim (16 x 128), not kv heads x head_dim.
        cfg = {**CFG, "num_experts": None, "head_dim": 16}
        values, _, issues = extract(cfg, [{"model.layers.0.linear_attn.k_proj.weight": t("BF16", 64, 64)}])
        self.assertEqual(values["head_dim"], 16)
        self.assertFalse([i for i in issues if "head_dim" in i])

    def test_qwen3_next_layer_types_from_interval(self):
        cfg = {**CFG, "model_type": "qwen3_next", "num_hidden_layers": 4, "full_attention_interval": 2, "num_experts": None}
        values, arch, _ = extract(cfg, HEADERS)
        self.assertEqual(values["layer_types"], ["linear_attention", "full_attention"] * 2)
        self.assertEqual(arch["attention"], "hybrid")

    def test_unknown_packing_is_not_guessed(self):
        values, _, issues = extract(CFG, [{"model.layers.0.q.qweight": t("I32", 4, 4)}])
        self.assertNotIn("params_total", values)
        self.assertTrue(issues)


class Compare(unittest.TestCase):
    def test_agree_only_when_every_value_matches(self):
        values, arch, issues = extract(CFG, HEADERS)
        ok = compare(record(head_dim=16, num_key_value_heads=2), values, arch, issues, "u")
        self.assertEqual(ok["verdict"], "agree")
        self.assertEqual(ok["fields"]["head_dim"]["file_value"], 16)
        bad = compare(record(head_dim=128), values, arch, issues, "u")
        self.assertEqual(bad["verdict"], "disagree")

    def test_field_it_cannot_recompute_is_partial_not_agree(self):
        values, arch, issues = extract(CFG, HEADERS)
        r = compare(record(head_dim=16, some_vendor_note=1), values, arch, issues, "u")
        self.assertEqual(r["verdict"], "partial")


class NemotronH(unittest.TestCase):
    CFG = {"model_type": "nemotron_h", "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2,
           "head_dim": 16, "max_position_embeddings": 4096, "mamba_num_heads": 8, "mamba_head_dim": 4,
           "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 2, "n_group": 1}

    def test_pattern_and_list_agree_with_the_curator(self):
        from hf_fetch import build_profile  # only to cross-check; verify_hf itself never imports the curator
        sup = {"attention": ["hybrid"], "standard_attention": [], "model_types_with_golden_case": ["nemotron_h"]}
        for extra in ({"hybrid_override_pattern": "ME*M-"},
                      {"layers_block_type": ["mamba", "moe", "attention", "linear_attention", "mlp"]}):
            cfg = {**self.CFG, **extra}
            values, arch, issues = extract(cfg, [])
            self.assertEqual(values["layer_types"], ["mamba", "moe", "attention", "mamba", "mlp"])
            self.assertEqual(arch["attention"], "hybrid")
            self.assertEqual(values["n_groups"], 2)
            rec = build_profile("nvidia/x", "a" * 40, cfg, [{}], None, sup)
            for f in rec["fields"].values():  # no headers here makes it candidate; compare skips candidates
                f["status"] = "provisional"
            report = compare(rec, values, {"model_type": "nemotron_h", "attention": "hybrid"}, issues, "https://x")
            for name in ("layer_types", "mamba_num_heads", "mamba_head_dim", "ssm_state_size", "conv_kernel", "n_groups"):
                self.assertTrue(report["fields"][name]["match"], name)

    def test_vl_llm_config_without_num_hidden_layers(self):
        # NVIDIA-Nemotron-3.5-Super-VL: llm_config has layers_block_type but no num_hidden_layers.
        llm = {k: v for k, v in self.CFG.items() if k != "num_hidden_layers"}
        cfg = {"model_type": "nemotron_h_omni", "llm_config": {**llm, "layers_block_type": ["mamba", "moe", "attention"]}}
        values, _, issues = extract(cfg, [])
        self.assertEqual(values["num_hidden_layers"], 3)
        self.assertEqual(values["layer_types"], ["mamba", "moe", "attention"])
        self.assertFalse([i for i in issues if "nemotron_h" in i])

    def test_qwen4_ngram_shards_are_lazy(self):
        self.assertEqual(tensor_group("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight"), "lazy")
        self.assertEqual(tensor_group("model.language_model.layers.1.ple.key_proj.weight"), "language")

    def test_nemotron_backbone_placement(self):
        from verify_hf import placement_counts
        hdr = [{"language_model.backbone.embeddings.weight": t("BF16", 4, 8), "language_model.backbone.norm_f.weight": t("BF16", 8),
                "language_model.lm_head.weight": t("BF16", 4, 8), "language_model.backbone.layers.0.mixer.in_proj.weight": t("BF16", 8, 8),
                "mlp1.1.weight": t("BF16", 8, 8)}]
        self.assertEqual(tensor_group("mlp1.1.weight"), "vision")
        self.assertEqual(placement_counts(hdr, 1), ([64], 32, 0, 40))

    def test_nextn_layers_are_mtp(self):
        self.assertEqual(tensor_group("model.language_model.layers.45.enorm.weight", 45), "mtp")
        self.assertEqual(tensor_group("model.language_model.layers.44.enorm.weight", 45), "language")
        self.assertEqual(tensor_group("model.language_model.layers.45.enorm.weight"), "language")

    def test_bad_pattern_is_an_issue(self):
        _, _, issues = extract({**self.CFG, "hybrid_override_pattern": "ME*M"}, [])
        self.assertTrue(any("nemotron_h" in i for i in issues))


if __name__ == "__main__":
    unittest.main()
