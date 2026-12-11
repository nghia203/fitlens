"""Offline tests for the parsing half of tools/hf_fetch.py (no network)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hf_fetch import split_params, build_profile, check_task, count_params, merge_new_fields, detect_attention, head_dim_from_tensors, in_scope_new, is_packed, parked_repos, VISION_TENSOR, placement_params, unpack_quantized  # noqa: E402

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

    def test_glm5_next_kda_mla_kpool(self):
        # As in zai-org/GLM-5.3-Flash: head_dim 0 (MLA), layer-0 k_proj belongs to a KDA layer.
        cfg = {"model_type": "glm5_next_text", "num_hidden_layers": 2, "hidden_size": 5120, "num_attention_heads": 64,
               "num_key_value_heads": 8, "head_dim": 0, "kv_lora_rank": 512, "qk_rope_head_dim": 0, "index_head_dim": 128,
               "index_kpool": 4, "indexer_types": ["full"], "max_position_embeddings": 4096,
               "layer_types": ["linear_attention", "deepseek_sparse_attention"],
               "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4}}
        rec = build_profile("x/y", SHA, cfg, [header(8, 128, 5120)], None, SUPPORTED)
        f = rec["fields"]
        self.assertNotIn("head_dim", f)
        self.assertFalse([n for n in rec["notes"] if "BLOCKER" in n and "head_dim" in n])
        self.assertEqual(f["index_kpool"]["value"], 4)
        self.assertEqual([f[k]["value"] for k in ("linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim",
                          "linear_num_value_heads", "linear_value_head_dim")], [4, 64, 128, 64, 128])
        self.assertIn("derived_from", f["linear_num_value_heads"])
        cfg["indexer_types"] = ["shared"]
        f = build_profile("x/y", SHA, cfg, [header(8, 128, 5120)], None, SUPPORTED)["fields"]
        self.assertEqual(f["indexer_types"]["value"], ["shared"])

    def test_kimi_layers_indexer_and_experts_per_token(self):
        # As in nvidia/Kimi-K3.1-Pro-NVFP4: 1-indexed layer lists, dsa_config, num_experts_per_token.
        cfg = {"model_type": "kimi_linear", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "kv_lora_rank": 8,
               "qk_rope_head_dim": 4, "max_position_embeddings": 4096, "num_experts": 8, "num_experts_per_token": 2,
               "linear_attn_config": {"num_heads": 4, "head_dim": 16, "short_conv_kernel_size": 4, "kda_layers": [1], "full_attn_layers": [2]},
               "dsa_config": {"dsa_layers": [2], "index_head_dim": 128}}
        f = build_profile("x/y", SHA, cfg, [], None, SUPPORTED)["fields"]
        self.assertEqual(f["layer_types"]["value"], ["linear_attention", "full_attention"])
        self.assertEqual((f["index_head_dim"]["value"], f["num_experts_per_tok"]["value"]), (128, 2))
        cfg["dsa_config"]["dsa_layers"] = [1]
        cfg["linear_attn_config"]["kda_layers"] = []
        notes = " ".join(build_profile("x/y", SHA, cfg, [], None, SUPPORTED)["notes"])
        self.assertIn("dsa_layers != full_attn_layers", notes)
        self.assertIn("does not split the layers", notes)

    def test_glm_moe_dsa_indexer_pattern_not_guessed(self):
        cfg = {"model_type": "glm_moe_dsa", "num_hidden_layers": 2, "num_attention_heads": 4, "kv_lora_rank": 8, "qk_rope_head_dim": 4}
        for ctx, blocked in ((1048576, True), (202752, False)):
            notes = " ".join(build_profile("x/y", SHA, {**cfg, "max_position_embeddings": ctx}, [], None, SUPPORTED)["notes"])
            self.assertEqual("indexer_types missing" in notes, blocked)

    def test_mistral_native_tensor_names(self):
        w = lambda *shape: {"dtype": "BF16", "shape": list(shape)}
        h = {"tok_embeddings.weight": w(10, 2), "norm.weight": w(2), "output.weight": w(10, 2), "lerope.alpha": w(4),
             "layers.0.attention.wo.weight": w(2, 2), "vision_encoder.transformer.layers.0.attention.wk.weight": w(3, 3),
             "patch_merger.merging_layer.weight": w(5), "mtp_dspark.backbone.layers.0.attention.wo.weight": w(7)}
        self.assertEqual(split_params([h]), (50, 14, 7, 0))
        self.assertEqual(placement_params([h], 1), ([8], 20, 0, 22, True))
        self.assertIsNone(head_dim_from_tensors([h], 1))

    def test_qwen4_qsa_indexer_fields(self):
        cfg = {"model_type": "qwen3", "num_hidden_layers": 2, "hidden_size": 5120, "num_attention_heads": 64,
               "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960,
               "indexer_head_dim": 128, "indexer_compress_ratio": 4}
        f = build_profile("x/y", SHA, cfg, [header(8, 128, 5120)], None, SUPPORTED)["fields"]
        self.assertEqual((f["index_head_dim"]["value"], f["indexer_compress_ratio"]["value"]), (128, 4))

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

    def test_moe_params_active_from_routed_experts(self):
        # 4 routed experts x 100 elements, 1 shared expert x 50, attention + router 2*... from header().
        h = header(2, 16, 64, layers=1)
        for e in range(4):
            h[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = {"dtype": "BF16", "shape": [10, 10], "data_offsets": [0, 0]}
        h["model.layers.0.mlp.shared_experts.up_proj.weight"] = {"dtype": "BF16", "shape": [5, 10], "data_offsets": [0, 0]}
        cfg = {"model_type": "qwen3_moe", "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
               "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 2048,
               "num_experts": 4, "num_experts_per_tok": 1}
        rec = build_profile("x/y", SHA, cfg, [h], None, SUPPORTED)
        total = rec["fields"]["params_total"]["value"]
        self.assertEqual(rec["fields"]["params_active"]["value"], total - 400 + 100)
        self.assertEqual(rec["status"], "provisional")

    def test_moe_without_expert_tensors_blocks(self):
        cfg = {"model_type": "qwen3_moe", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
               "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 2048,
               "num_experts": 4, "num_experts_per_tok": 1}
        rec = build_profile("x/y", SHA, cfg, [header(2, 16, 64)], None, SUPPORTED)
        self.assertNotIn("params_active", rec["fields"])
        self.assertEqual(rec["status"], "candidate")

    def test_mxfp4_counts_two_values_per_byte_and_skips_scales(self):
        # Same layout as gpt-oss: U8 blocks [E, rows, n_blocks, 16] + U8 scales [E, rows, n_blocks].
        h = {"m.layers.0.mlp.experts.down_proj_blocks": {"dtype": "U8", "shape": [2, 4, 3, 16]},
             "m.layers.0.mlp.experts.down_proj_scales": {"dtype": "U8", "shape": [2, 4, 3]},
             "m.layers.0.mlp.router.weight": {"dtype": "BF16", "shape": [2, 8]}}
        total, _ = count_params([h])
        self.assertEqual(total, 2 * (2 * 4 * 3 * 16) + 16)
        self.assertFalse(any(is_packed(n, i) for n, i in h.items()))
        self.assertTrue(is_packed("x.qweight", {"dtype": "I32", "shape": [4]}))  # GPTQ etc. still blocks

    def test_linear_attention_layers_make_it_hybrid(self):
        # Qwen3.5: Gated DeltaNet layers have no per-token KV, so plain "gqa" would overcount 4x.
        cfg = {"num_attention_heads": 16, "num_key_value_heads": 4,
               "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
        self.assertEqual(detect_attention(cfg), "hybrid")

    def test_deepseek_v4_is_compressed_not_mqa(self):
        # DeepSeek-V4: num_key_value_heads 1, but the cache is a raw window + per-layer compressed K, not MQA K+V.
        cfg = {"model_type": "deepseek_v4", "num_hidden_layers": 3, "hidden_size": 1024, "num_attention_heads": 8,
               "num_key_value_heads": 1, "head_dim": 512, "sliding_window": 128, "index_head_dim": 128,
               "compress_ratios": [0, 4, 128, 0], "max_position_embeddings": 4096}
        self.assertEqual(detect_attention(cfg), "compressed")
        rec = build_profile("x/y", SHA, cfg, [header(1, 512, 1024, layers=3)], None, SUPPORTED)
        self.assertEqual(rec["fields"]["compress_ratios"]["value"], [0, 4, 128, 0])
        self.assertFalse(rec["engine_supported"])  # SUPPORTED here has no "compressed"

    def test_deepseek_v41_nested_text_config(self):
        # DeepSeek-V4.1: multimodal wrapper deepseek_v41, language model in text_config with kv_source_layer_ids.
        tc = {"model_type": "deepseek_v41_text", "num_hidden_layers": 3, "hidden_size": 1024, "num_attention_heads": 8,
              "num_key_value_heads": 1, "head_dim": 512, "sliding_window": 128, "index_head_dim": 128,
              "compress_ratios": [0, 2, 2, 0], "kv_source_layer_ids": [1], "max_position_embeddings": 4096}
        cfg = {"model_type": "deepseek_v41", "text_config": tc}
        rec = build_profile("x/y", SHA, cfg, [header(1, 512, 1024, layers=3)], None, SUPPORTED)
        self.assertEqual(rec["architecture"]["model_type"], "deepseek_v41_text")
        self.assertEqual(rec["architecture"]["attention"], "compressed")
        self.assertEqual(rec["fields"]["kv_source_layer_ids"]["value"], [1])
        self.assertEqual(rec["fields"]["num_hidden_layers"]["value"], 3)

    def test_dsa_index_head_dim_is_read(self):
        cfg = {"model_type": "deepseek_v32", "num_hidden_layers": 2, "hidden_size": 1024, "num_attention_heads": 8,
               "kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128, "max_position_embeddings": 4096}
        rec = build_profile("x/y", SHA, cfg, [header(8, 128, 1024)], None, SUPPORTED)
        self.assertEqual(rec["fields"]["index_head_dim"]["value"], 128)

    def test_known_quant_formats_unpacked_unknown_still_packed(self):
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        nv = [{"a.weight": t("U8", 8, 4), "a.weight_scale": t("F8_E4M3", 8, 1), "a.input_scale": t("F32"), "r.scale": t("BF16", 4)}]
        total, _ = count_params(unpack_quantized({"quantization_config": {"quant_method": "modelopt"}}, nv))
        self.assertEqual(total, 64 + 4)  # router .scale is a real parameter, only quantization scales drop
        awq = [{"a.qweight": t("I32", 8, 2), "a.qzeros": t("I32", 1, 2), "a.scales": t("BF16", 1, 16)}]
        h = unpack_quantized({"text_config": {"quantization_config": {"quant_method": "awq", "bits": 4}}}, awq)
        self.assertEqual(count_params(h)[0], 128)
        self.assertFalse(any(is_packed(n, i) for n, i in h[0].items()))
        h = unpack_quantized({"quantization_config": {"quant_method": "bitsandbytes", "bits": 4}}, awq)
        self.assertTrue(any(is_packed(n, i) for n, i in h[0].items()))
        h = unpack_quantized({"quantization_config": {"quant_method": "modelopt_mixed"}}, nv)
        self.assertEqual(count_params(h)[0], 64 + 4)

    def test_gptq_qweight_is_transposed_and_unpacked(self):
        # Qwen/Qwen3.5-122B-A10B-GPTQ-Int4: qweight I32 [in/8, out], qzeros I32 [in/128, out/8], scales [in/128, out], g_idx [in].
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        g = [{"m.k_proj.qweight": t("I32", 32, 64), "m.k_proj.qzeros": t("I32", 2, 8), "m.k_proj.scales": t("F16", 2, 64),
              "m.k_proj.g_idx": t("I32", 256), "m.norm.weight": t("BF16", 64)}]
        h = unpack_quantized({"quantization_config": {"quant_method": "gptq", "bits": 4}}, g)
        self.assertEqual(h[0]["m.k_proj.weight"]["shape"], [64, 256])  # torch [out, in], so head_dim reads rows
        self.assertEqual(count_params(h)[0], 64 * 256 + 64)
        self.assertFalse(any(is_packed(n, i) for n, i in h[0].items()))

    def test_ct_fp4_pack_quantized_unpacks(self):
        # ibm-granite/granite-4.2-8b-nvfp4 / -mxfp4: U8 weight_packed [out, in/2]; scales (F8_E4M3 or U8) and global scales drop.
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        for fmt, scale in (("nvfp4-pack-quantized", "F8_E4M3"), ("mxfp4-pack-quantized", "U8")):
            g = [{"m.k_proj.weight_packed": t("U8", 16, 32), "m.k_proj.weight_scale": t(scale, 16, 4),
                  "m.k_proj.weight_global_scale": t("F32", 1), "m.k_proj.input_global_scale": t("F32", 1), "m.norm.weight": t("BF16", 16)}]
            h = unpack_quantized({"quantization_config": {"quant_method": "compressed-tensors", "format": fmt}}, g)
            self.assertEqual(h[0]["m.k_proj.weight"]["shape"], [16, 64], fmt)
            self.assertEqual(count_params(h)[0], 16 * 64 + 16, fmt)
            self.assertFalse(any(is_packed(n, i) for n, i in h[0].items()), fmt)

    def test_hub_nvfp4_u8_counted_once_or_twice(self):
        # Hub per-dtype U8 is bytes in Kimi-K3.1-Pro-NVFP4 but values in Qwen3.6-35B-A3B-NVFP4; both readings pass.
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        cfg = {"model_type": "qwen3", "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1, "head_dim": 8,
               "max_position_embeddings": 64, "quantization_config": {"quant_method": "modelopt"}}
        hdr = [{"model.layers.0.mlp.weight": t("U8", 8, 4), "model.embed_tokens.weight": t("BF16", 8, 8)}]
        for api in (64 + 64, (32 + 64, 32 + 64 + 32)):
            rec = build_profile("x/y", SHA, cfg, hdr, api, SUPPORTED)
            self.assertFalse([n for n in rec["notes"] if "Hub API" in n and "differ" in n], api)
        rec = build_profile("x/y", SHA, cfg, hdr, (50, 70), SUPPORTED)
        self.assertTrue([n for n in rec["notes"] if "differ" in n])

    def test_quantized_base_model_count_is_the_fallback(self):
        # nvidia/DeepSeek-V4.1-Flash-1017-NVFP4: unpacked header = base model count; the Hub's own count fits neither reading.
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        cfg = {"model_type": "qwen3", "num_hidden_layers": 1, "hidden_size": 8, "num_attention_heads": 1, "head_dim": 8,
               "max_position_embeddings": 64}
        hdr = [{"model.layers.0.mlp.weight": t("BF16", 8, 8), "model.embed_tokens.weight": t("BF16", 8, 8)}]
        rec = build_profile("x/y", SHA, cfg, hdr, 100, SUPPORTED, ("org/base", 128))
        self.assertFalse([n for n in rec["notes"] if n.startswith("BLOCKER") and "Hub API" in n])
        self.assertTrue([n for n in rec["notes"] if "org/base" in n])
        rec = build_profile("x/y", SHA, cfg, hdr, 100, SUPPORTED, ("org/base", 200))
        self.assertTrue([n for n in rec["notes"] if "differ" in n and "BLOCKER" in n])

    def test_deepseek_v4_fp4_experts_unpack(self):
        # DeepSeek-V4-Flash: Hub counts I8 x2 (I8 283467841536) and has no F8_E8M0 entry for the block scales.
        dsv4 = [{"l.ffn.experts.0.w1.weight": {"dtype": "I8", "shape": [8, 32]}, "l.ffn.experts.0.w1.scale": {"dtype": "F8_E8M0", "shape": [8, 2]},
                 "l.attn.wkv.weight": {"dtype": "F8_E4M3", "shape": [4, 64]}, "l.attn.wkv.scale": {"dtype": "F8_E8M0", "shape": [1, 1]}}]
        h = unpack_quantized({"expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}, dsv4)
        self.assertEqual(count_params(h)[0], 512 + 256)
        self.assertFalse(any(is_packed(n, i) for n, i in h[0].items()))
        self.assertEqual(unpack_quantized({"quantization_config": {"quant_method": "fp8"}}, dsv4), dsv4)  # no expert_dtype: untouched

    def test_qwen3_next_layer_types_derived_from_interval(self):
        tc = {"model_type": "qwen3_next", "num_hidden_layers": 8, "hidden_size": 1024, "num_attention_heads": 8,
              "num_key_value_heads": 2, "head_dim": 128, "max_position_embeddings": 4096, "full_attention_interval": 4}
        rec = build_profile("x/y", SHA, tc, [header(2, 128, 1024, layers=8)], None, SUPPORTED)
        lt = rec["fields"]["layer_types"]
        self.assertEqual(lt["value"], ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"])
        self.assertEqual(lt["method"], "derived")
        self.assertEqual(len(lt["sources"]), 2)
        self.assertEqual(lt["derived_from"]["inputs"], ["num_hidden_layers", "full_attention_interval"])
        self.assertEqual(rec["architecture"]["attention"], "hybrid")
        tc.pop("full_attention_interval")
        rec = build_profile("x/y", SHA, tc, [header(2, 128, 1024, layers=8)], None, SUPPORTED)
        self.assertTrue(any("BLOCKER" in n and "full_attention_interval" in n for n in rec["notes"]))

    def test_byte_level_local_layers_blocked(self):
        tc = {"model_type": "bolmo", "num_hidden_layers": 2, "hidden_size": 1024, "num_attention_heads": 8,
              "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 4096, "num_local_decoder_layers": 4}
        rec = build_profile("x/y", SHA, tc, [header(8, 128, 1024)], None, SUPPORTED)
        self.assertEqual(rec["status"], "candidate")
        self.assertTrue(any("BLOCKER" in n and "byte-level" in n for n in rec["notes"]))

    def test_gemma4_fields_and_top_k_experts(self):
        tc = {"model_type": "gemma4_text", "num_hidden_layers": 2, "hidden_size": 1024, "num_attention_heads": 8,
              "num_key_value_heads": 8, "head_dim": 128, "global_head_dim": 512, "num_global_key_value_heads": 2,
              "attention_k_eq_v": False, "num_kv_shared_layers": 0, "max_position_embeddings": 4096,
              "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 512,
              "num_experts": 4, "top_k_experts": 2}
        f = build_profile("x/y", SHA, {"text_config": tc}, [header(8, 128, 1024)], None, SUPPORTED)["fields"]
        self.assertEqual([f[k]["value"] for k in ("global_head_dim", "num_global_key_value_heads", "attention_k_eq_v",
                                                   "num_kv_shared_layers", "num_experts_per_tok")], [512, 2, False, 0, 2])
        # llama.cpp TextModel.filter_tensors drops audio/vision towers and their embed_* projections (mmproj).
        h = {**header(8, 128, 1024), "model.audio_tower.layers.0.w": {"dtype": "BF16", "shape": [7]},
             "model.embed_audio.embedding_projection.weight": {"dtype": "BF16", "shape": [3]},
             "model.embed_vision.embedding_projection.weight": {"dtype": "BF16", "shape": [2]}}
        f = build_profile("x/y", SHA, {"text_config": tc}, [h], None, SUPPORTED)["fields"]
        self.assertEqual(f["params_total"]["value"] - f["params_language"]["value"], 12)
        for bad, word in (({"global_head_dim": None}, "global_head_dim"), ({"num_kv_shared_layers": 2}, "reuses KV"),
                          ({"use_bidirectional_attention": "all"}, "bidirectional"), ({"layer_types": None}, "layer_types")):
            rec = build_profile("x/y", SHA, {"text_config": {**tc, **bad}}, [header(8, 128, 1024)], None, SUPPORTED)
            self.assertTrue(any("BLOCKER" in n and word in n for n in rec["notes"]), bad)

    def test_multimodal_mtp_repo_splits_language_params(self):
        # Qwen3.5 layout: GGUF holds model.language_model.* + lm_head; vision ships as mmproj, MTP is optional.
        cfg = {"model_type": "qwen3_5", "text_config": {
            "model_type": "qwen3_5_text", "num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 4096,
            "layer_types": ["linear_attention", "full_attention"], "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "dtype": "bfloat16", "mamba_ssm_dtype": "float32"}}
        h = {"model.language_model.layers.1.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [32, 64]},
             "model.visual.blocks.0.attn.qkv.weight": {"dtype": "BF16", "shape": [10, 10]},
             "mtp.layers.0.mlp.up_proj.weight": {"dtype": "BF16", "shape": [5, 10]}}
        f = build_profile("x/y", SHA, cfg, [h], None, SUPPORTED)["fields"]
        self.assertEqual((f["params_total"]["value"], f["params_language"]["value"], f["params_mtp"]["value"]),
                         (2048 + 100 + 50, 2048, 50))
        self.assertEqual(f["linear_num_value_heads"]["value"], 4)
        self.assertEqual(f["linear_conv_kernel_dim"]["value"], 4)
        # transformers >= 4.56 key "dtype" lands in torch_dtype; vLLM's GDN ssm dtype is kept separately.
        self.assertEqual((f["torch_dtype"]["value"], f["mamba_ssm_dtype"]["value"]), ("bfloat16", "float32"))

    def test_per_layer_params_for_llama_cpp_placement(self):
        # Qwen3.5 layout: tie flag only at the top level, lm_head present, vision and mtp.* excluded.
        cfg = {"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": {
            "model_type": "qwen3_5_text", "num_hidden_layers": 2, "hidden_size": 4, "num_attention_heads": 2,
            "num_key_value_heads": 1, "head_dim": 2, "max_position_embeddings": 4096}}
        bf = lambda *shape: {"dtype": "BF16", "shape": list(shape)}  # noqa: E731
        h = {"model.language_model.embed_tokens.weight": bf(10, 4), "lm_head.weight": bf(10, 4),
             "model.language_model.norm.weight": bf(4),
             "model.language_model.layers.0.self_attn.k_proj.weight": bf(2, 4),
             "model.language_model.layers.1.self_attn.k_proj.weight": bf(2, 4),
             "model.language_model.layers.1.mlp.experts.gate_up_proj": bf(3, 4),
             "model.visual.blocks.0.attn.qkv.weight": bf(7), "mtp.layers.0.mlp.up_proj.weight": bf(5)}
        f = build_profile("x/y", SHA, cfg, [h], None, SUPPORTED)["fields"]
        self.assertEqual(f["tie_word_embeddings"]["value"], False)
        self.assertEqual(f["params_per_layer"]["value"], [8, 20])
        self.assertEqual((f["params_embedding"]["value"], f["params_output"]["value"]), (40, 44))
        self.assertEqual(sum(f["params_per_layer"]["value"]) + 40 + 44, f["params_language"]["value"])

    def test_gemma4_per_layer_embeddings_placement(self):
        # llama.cpp c09e86b gemma4.cpp L66-68: embed_tokens_per_layer is an input tensor (CPU, own field: never duplicated as
        # the output of a tied model); the PLE projection and its norm are layer 0 tensors.
        bf = lambda *shape: {"dtype": "BF16", "shape": list(shape)}  # noqa: E731
        h = {"model.language_model.embed_tokens.weight": bf(10, 4), "model.language_model.norm.weight": bf(4),
             "model.language_model.embed_tokens_per_layer.weight": bf(10, 6),
             "model.language_model.per_layer_model_projection.weight": bf(6, 4),
             "model.language_model.per_layer_projection_norm.weight": bf(3),
             "model.language_model.layers.0.self_attn.k_proj.weight": bf(2, 4),
             "model.language_model.layers.1.self_attn.k_proj.weight": bf(2, 4)}
        self.assertEqual(placement_params([h], 2), ([8 + 24 + 3, 8], 40, 60, 4, False))

    def test_deepseek_v41_engram_vision_and_dspark_split(self):
        # V4.1 root names: embed/head, vision.*/aligner.*/image_* (mmproj), mtp.* (--dspark GGUF), and the Engram
        # table layers.N.engram.embed.weight, which llama.cpp reads lazily from disk: out of language and active params.
        tc = {"model_type": "deepseek_v41_text", "num_hidden_layers": 2, "hidden_size": 4, "num_attention_heads": 2,
              "num_key_value_heads": 1, "head_dim": 4, "compress_ratios": [0, 4], "max_position_embeddings": 4096,
              "n_routed_experts": 4, "num_experts_per_tok": 1, "tie_word_embeddings": False}
        bf = lambda *shape: {"dtype": "BF16", "shape": list(shape)}  # noqa: E731
        h = {"embed.weight": bf(10, 4), "head.weight": bf(10, 4), "norm.weight": bf(4),
             "layers.0.attn.wkv.weight": bf(4, 4), "layers.1.attn.wkv.weight": bf(4, 4),
             **{f"layers.1.ffn.experts.{e}.w1.weight": bf(2, 4) for e in range(4)},
             "layers.1.engram.wkv.weight": bf(3), "layers.1.engram.embed.weight": bf(1000),
             "vision.blocks.0.attn.wqkv.weight": bf(7), "aligner.w1.bias": bf(2), "image_newline": bf(4),
             "mtp.0.attn.wkv.weight": bf(5)}
        rec = build_profile("x/y", SHA, {"model_type": "deepseek_v41", "text_config": tc}, [h], None,
                            {**SUPPORTED, "attention": SUPPORTED["attention"] + ["compressed"],
                             "model_types_with_golden_case": ["deepseek_v41_text"]})
        f = rec["fields"]
        self.assertEqual(rec["status"], "provisional", rec["notes"])
        self.assertEqual(f["params_total"]["value"], 40 + 40 + 4 + 16 + 16 + 32 + 3 + 1000 + 7 + 2 + 4 + 5)
        self.assertEqual(f["params_language"]["value"], 40 + 40 + 4 + 16 + 16 + 32 + 3)
        self.assertEqual(f["params_per_layer"]["value"], [16, 16 + 32 + 3])
        self.assertEqual((f["params_embedding"]["value"], f["params_output"]["value"]), (40, 44))
        self.assertEqual(f["params_active"]["value"], f["params_language"]["value"] - 32 + 8)  # no vision, mtp or Engram table
        self.assertIn("--dspark", f["params_mtp"]["note"])

    def test_per_layer_params_not_guessed(self):
        cfg = {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "head_dim": 16,
               "max_position_embeddings": 4096, "tie_word_embeddings": True}
        h = header(4, 16, 64)
        h["model.embed_tokens.weight"] = {"dtype": "BF16", "shape": [10, 64]}
        self.assertIn("params_per_layer", build_profile("x/y", SHA, cfg, [h], None, SUPPORTED)["fields"])
        for bad in ({"lm_head.weight": {"dtype": "BF16", "shape": [10, 64]}},  # tied but has lm_head
                    {"model.rotary.weight": {"dtype": "BF16", "shape": [3]}}):  # tensor of unknown placement
            rec = build_profile("x/y", SHA, cfg, [{**h, **bad}], None, SUPPORTED)
            self.assertNotIn("params_per_layer", rec["fields"])
            self.assertTrue(any("No per-layer params" in n for n in rec["notes"]))
        no_tie = {k: v for k, v in cfg.items() if k != "tie_word_embeddings"}
        self.assertNotIn("params_per_layer", build_profile("x/y", SHA, no_tie, [h], None, SUPPORTED)["fields"])

    def test_text_only_repo_has_no_params_language(self):
        rec = build_profile("x/y", SHA, {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4,
                                         "head_dim": 16, "max_position_embeddings": 4096}, [header(4, 16, 64)], None, SUPPORTED)
        self.assertNotIn("params_language", rec["fields"])

    def test_refetch_same_revision_keeps_verified_fields(self):
        old = {"status": "verified", "fields": {"head_dim": {"value": 128, "status": "verified", "note": "checked"}}}
        new = {"status": "provisional", "fields": {"head_dim": {"value": 128, "status": "provisional"},
                                                   "params_language": {"value": 7, "status": "provisional"}}}
        merged = merge_new_fields(old, new)
        self.assertEqual(merged["fields"]["head_dim"], old["fields"]["head_dim"])
        self.assertEqual(merged["fields"]["params_language"]["value"], 7)
        self.assertEqual(merged["status"], "provisional")
        self.assertIs(merge_new_fields(old, {"fields": {"head_dim": {}}}), old)

    def test_head_dim_helper(self):
        self.assertEqual(head_dim_from_tensors([header(2, 96, 768)], 2), 96)

    def test_head_dim_from_fused_qkv(self):
        # Phi-4 layout: 40 q heads + 2 x 10 kv heads, head_dim 128 -> 7680 rows.
        h = {"model.layers.0.self_attn.qkv_proj.weight": {"dtype": "BF16", "shape": [7680, 5120]}}
        self.assertEqual(head_dim_from_tensors([h], 10, 40), 128)
        self.assertIsNone(head_dim_from_tensors([h], 10))  # without n_heads we cannot split it
        # Nemotron Omni: the only layers.0 k_proj belongs to the audio tower, not the language model.
        omni = {"sound_encoder.encoder.layers.0.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [1024, 1024]}}
        self.assertIsNone(head_dim_from_tensors([omni], 2))


NEMOTRON = {"model_type": "nemotron_h", "num_hidden_layers": 5, "hidden_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 4096, "sliding_window": None,
            "mamba_num_heads": 8, "mamba_head_dim": 4, "ssm_state_size": 16, "conv_kernel": 4, "n_groups": 2, "n_group": 1}
NEMOTRON_HDR = {"backbone.layers.0.mixer.in_proj.weight": {"dtype": "BF16", "shape": [8, 64], "data_offsets": [0, 0]}}


class NemotronHTest(unittest.TestCase):
    SUP = {**SUPPORTED, "model_types_with_golden_case": ["nemotron_h"]}
    WANT = ["mamba", "moe", "attention", "mamba", "mlp"]

    def test_pattern_string_and_block_list_give_the_same_layer_types(self):
        for cfg in ({**NEMOTRON, "hybrid_override_pattern": "ME*M-"},
                    {**NEMOTRON, "layers_block_type": ["mamba", "moe", "attention", "mamba", "mlp"]}):
            self.assertEqual(detect_attention(cfg), "hybrid")
            rec = build_profile("nvidia/x", SHA, cfg, [NEMOTRON_HDR], None, self.SUP)
            self.assertEqual(rec["architecture"]["attention"], "hybrid")
            self.assertEqual(rec["fields"]["layer_types"]["value"], self.WANT)
            self.assertEqual(rec["fields"]["layer_types"]["method"], "derived")
            self.assertEqual(rec["fields"]["n_groups"]["value"], 2)  # Mamba groups, not the MoE n_group
            self.assertEqual(rec["fields"]["mamba_num_heads"]["value"], 8)
            self.assertFalse([n for n in rec["notes"] if "nemotron_h" in n])

    def test_missing_num_hidden_layers_is_the_pattern_length(self):
        # transformers NemotronHConfig.num_hidden_layers = len(layers_block_type); VL llm_config omits the key.
        llm = {k: v for k, v in NEMOTRON.items() if k != "num_hidden_layers"}
        cfg = {"model_type": "nemotron_h_omni", "llm_config": {**llm, "layers_block_type": self.WANT}}
        rec = build_profile("nvidia/x", SHA, cfg, [NEMOTRON_HDR], None, self.SUP)
        f = rec["fields"]["num_hidden_layers"]
        self.assertEqual((f["value"], f["method"]), (5, "derived"))
        self.assertEqual(rec["fields"]["layer_types"]["value"], self.WANT)
        self.assertFalse([n for n in rec["notes"] if "nemotron_h" in n])

    def test_unknown_block_or_missing_sizes_block_the_profile(self):
        rec = build_profile("nvidia/x", SHA, {**NEMOTRON, "hybrid_override_pattern": "ME*MX"}, [NEMOTRON_HDR], None, self.SUP)
        self.assertNotIn("layer_types", rec["fields"])
        self.assertEqual(rec["status"], "candidate")
        cfg = {k: v for k, v in NEMOTRON.items() if k != "n_groups"}
        rec = build_profile("nvidia/x", SHA, {**cfg, "hybrid_override_pattern": "ME*M-"}, [NEMOTRON_HDR], None, self.SUP)
        self.assertTrue(any("n_groups" in n for n in rec["notes"]))
        self.assertEqual(rec["status"], "candidate")


class CheckTaskTest(unittest.TestCase):
    def test_rejects_embedding_and_reranker(self):
        check_task("org/llm", {"pipeline_tag": "text-generation"})
        check_task("org/vlm", {"pipeline_tag": "image-text-to-text"})  # decoder LLM with vision, e.g. Qwen3.5
        for tag in ("feature-extraction", "text-ranking", "sentence-similarity", None):
            with self.assertRaises(SystemExit):
                check_task("org/x", {"pipeline_tag": tag})


class Qwen4ExpTensors(unittest.TestCase):
    # Qwen/Qwen3.8-Flash-Next: PLE n-gram shards are read lazily; the trunk's hyper_connection_mixer is the output head.
    def test_ngram_shards_lazy_and_hc_mixer_on_output(self):
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        p = "model.language_model."
        hdr = [{p + "embed_tokens.weight": t("BF16", 4, 8), "lm_head.weight": t("BF16", 4, 8),
                p + "hyper_connection_mixer.hc_norm.weight": t("BF16", 8, 2),
                p + "hyper_connection_mixer.input_mix_weight_down.weight": t("BF16", 4, 16),
                p + "layers.0.mlp.down_proj.weight": t("BF16", 8, 8),
                p + "layers.0.ple.key_proj.weight": t("BF16", 8, 2),
                p + "layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": t("BF16", 100, 8),
                p + "layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight": t("BF16", 100, 8)}]
        lang, _, _, lazy = split_params(hdr)
        self.assertEqual(lazy, 1600)
        per, emb, _, out, has_head = placement_params(hdr, 1)
        self.assertEqual((per, emb, out, has_head), ([64 + 16], 32, 32 + 16 + 64, True))
        self.assertEqual(sum(per) + emb + out, lang)


class NextNLayers(unittest.TestCase):
    # zai-org/GLM-5.3-Flash: num_hidden_layers 45, num_nextn_predict_layers 1, NextN block stored as layers.45.
    def test_layers_past_num_hidden_layers_are_mtp_only_with_nextn(self):
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        hdr = [{"model.embed_tokens.weight": t("BF16", 4, 8), "lm_head.weight": t("BF16", 4, 8), "model.norm.weight": t("BF16", 8),
                "model.layers.0.mlp.down_proj.weight": t("BF16", 8, 8), "model.layers.1.enorm.weight": t("BF16", 8),
                "model.layers.1.eh_proj.weight": t("BF16", 8, 16)}]
        self.assertEqual(split_params(hdr, 1)[2], 8 + 128)
        self.assertEqual(split_params(hdr)[2], 0)
        per, emb, _, out, _ = placement_params(hdr, 1, 1)
        self.assertEqual((per, emb, out), ([64], 32, 40))
        with self.assertRaises(ValueError):  # without NextN in config a layer past the count is still an error
            placement_params(hdr, 1)


class NemotronPlacement(unittest.TestCase):
    # nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 names; the plain repos drop the language_model. prefix.
    def test_backbone_embeddings_norm_f_and_vl_projector(self):
        t = lambda d, *s: {"dtype": d, "shape": list(s)}
        for p in ("", "language_model."):
            hdr = [{p + "backbone.embeddings.weight": t("BF16", 4, 8), p + "backbone.norm_f.weight": t("BF16", 8),
                    p + "lm_head.weight": t("BF16", 4, 8), p + "backbone.layers.0.mixer.in_proj.weight": t("BF16", 8, 8),
                    "mlp1.1.weight": t("BF16", 8, 8), "vision_projector.vision_final_layernorm.weight": t("BF16", 8)}]
            lang, vis, _, _ = split_params(hdr)
            self.assertEqual(vis, 72, p)
            per, emb, _, out, has_head = placement_params(hdr, 1)
            self.assertEqual((per, emb, out, has_head), ([64], 32, 40, True), p)
            self.assertEqual(sum(per) + emb + out, lang, p)


class VisionTensors(unittest.TestCase):
    def test_gemma4_unified_vision_embedder_goes_to_mmproj(self):
        # llama.cpp TextModel.filter_tensors drops any name containing "vision_".
        for name in ("model.vision_embedder.patch_dense.weight", "model.vision_embedder.pos_embedding"):
            self.assertTrue(VISION_TENSOR.search(name), name)
        self.assertFalse(VISION_TENSOR.search("model.language_model.layers.0.mlp.down_proj.weight"))


class CompressedTensorsPack(unittest.TestCase):
    # As in google/gemma-4-E4B-it-qat-w4a16-ct: llm-compressor W4A16 pack-quantized, group 32.
    CFG = {"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
           "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 32, "strategy": "group"}}}}}

    def test_packed_int32_counts_eight_params_and_drops_metadata(self):
        h = {"model.layers.0.mlp.down_proj.weight_packed": {"dtype": "I32", "shape": [2560, 1280]},
             "model.layers.0.mlp.down_proj.weight_scale": {"dtype": "BF16", "shape": [2560, 320]},
             "model.layers.0.mlp.down_proj.weight_shape": {"dtype": "I64", "shape": [2]},
             "model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 4]}}
        out = unpack_quantized(self.CFG, [h])[0]
        self.assertEqual(sorted(out), ["model.embed_tokens.weight", "model.layers.0.mlp.down_proj.weight"])
        self.assertEqual(count_params([out])[0], 2560 * 10240 + 40)

    def test_mixed_bits_stay_unknown(self):
        cfg = {"quantization_config": {**self.CFG["quantization_config"], "config_groups": {
            "a": {"weights": {"num_bits": 4}}, "b": {"weights": {"num_bits": 8}}}}}
        h = {"x.weight_packed": {"dtype": "I32", "shape": [2, 2]}}
        self.assertEqual(unpack_quantized(cfg, [h]), [h])


class Discover(unittest.TestCase):
    def test_scope_and_order(self):
        disc = {"allowed_pipeline_tags": ["text-generation", "image-text-to-text"], "released_on_or_after": "2026-01-01"}
        listed = {
            "a/old": {"pipeline_tag": "text-generation", "createdAt": "2024-07-01T00:00:00.000Z", "downloads": 10**7},
            "a/ocr": {"pipeline_tag": "image-to-text", "createdAt": "2026-03-01T00:00:00.000Z", "downloads": 10**6},
            "a/tail": {"pipeline_tag": "text-generation", "createdAt": "2026-02-01T00:00:00.000Z", "downloads": 5},
            "a/hit": {"pipeline_tag": "image-text-to-text", "createdAt": "2026-12-03T00:00:00.000Z", "downloads": 185717},
            "a/known": {"pipeline_tag": "text-generation", "createdAt": "2026-05-01T00:00:00.000Z", "downloads": 10**6},
            "a/nodate": {"pipeline_tag": "text-generation", "downloads": 10**6},
            "a/x-MLX-4bit": {"pipeline_tag": "text-generation", "createdAt": "2026-08-14T00:00:00.000Z", "downloads": 10**6,
                             "library_name": "mlx", "tags": ["mlx"]},
        }
        self.assertEqual(in_scope_new(listed, {"a/known"}, disc), ["a/hit", "a/tail"])

    def test_repos_with_a_needs_note_and_no_record_are_parked(self):
        listed = {"Org/Stuck-VL": {}, "org/new": {}, "org/known": {}}
        needs = {"org--stuck-vl", "org--known"}  # a resolved model keeps its needs note next to its record
        self.assertEqual(parked_repos(listed, {"org/known"}, needs), ["Org/Stuck-VL"])


if __name__ == "__main__":
    unittest.main()
