#!/usr/bin/env python3
"""Discover and profile models from the Hugging Face Hub (stdlib only).

  python3 tools/hf_fetch.py discover                 # new repos + profiles due for a revision re-check (JSON)
  python3 tools/hf_fetch.py profile Qwen/Qwen3-32B   # print a profile built from the pinned commit
  python3 tools/hf_fetch.py profile Qwen/Qwen3-32B --write

How accuracy is protected:
  * Everything is read from files at a pinned commit SHA (config.json + safetensors headers via
    HTTP range requests, as documented at https://huggingface.co/docs/safetensors/metadata_parsing).
  * head_dim is taken from config, or measured from the layer-0 k_proj tensor shape. Never from hidden_size / heads.
  * The parameter count from the headers is cross-checked against the Hub API's own count.
  * Anything missing, unsupported or inconsistent leaves the record at status=candidate with a note.
Set HF_TOKEN for gated repos.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT, iter_data_files, load_json, load_policy, model_slug, parse_duration  # noqa: E402

HUB = "https://huggingface.co"
TODAY = date.today().isoformat()
PACKED_DTYPES = {"I32", "U8", "I8", "U32"}  # packed/quantized storage: header element count != params


def _req(url: str, headers: dict | None = None) -> urllib.request.Request:
    h = {"User-Agent": "fitlens-data-bot/1.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def get_json(url: str) -> dict | list:
    with urllib.request.urlopen(_req(url), timeout=60) as resp:
        return json.load(resp)


def get_bytes(url: str, start: int, end: int) -> bytes:
    with urllib.request.urlopen(_req(url, {"Range": f"bytes={start}-{end}"}), timeout=60) as resp:
        return resp.read()


def safetensors_header(url: str) -> dict:
    n = struct.unpack("<Q", get_bytes(url, 0, 7))[0]
    if n > 100_000_000:
        raise ValueError(f"header too large ({n} bytes) at {url}")
    return json.loads(get_bytes(url, 8, 7 + n))


# ---------------------------------------------------------------- parsing (pure, unit-tested)

def text_config(cfg: dict) -> dict:
    """Multimodal repos nest the language model under text_config / llm_config."""
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(key), dict):
            merged = dict(cfg[key])
            merged.setdefault("model_type", cfg.get("model_type"))
            return merged
    return cfg


QWEN3_NEXT_CONFIG_URL = ("https://github.com/huggingface/transformers/blob/71365fe1/"
                         "src/transformers/models/qwen3_next/configuration_qwen3_next.py")
QWEN3_NEXT_EXCERPT = ('interval_pattern = kwargs.pop("full_attention_interval", 4)\n'
                      'self.layer_types = ["linear_attention" if bool((i + 1) % interval_pattern) else "full_attention" '
                      'for i in range(self.num_hidden_layers)]')


QWEN3_NEXT_DERIVED = {"formula": "layer i is full_attention if (i + 1) % full_attention_interval == 0, else linear_attention",
                      "inputs": ["num_hidden_layers", "full_attention_interval"]}

KDA_DERIVED = {"formula": "KDA as Gated DeltaNet sizes: linear_num_key_heads = linear_num_value_heads = linear_attn_config.num_heads, "
                          "linear_key_head_dim = linear_value_head_dim = linear_attn_config.head_dim, "
                          "linear_conv_kernel_dim = linear_attn_config.short_conv_kernel_size",
               "inputs": ["linear_attn_config"]}


def qwen3_next_layer_types(n_layers: int, interval: int) -> list[str]:
    """transformers Qwen3NextConfig when config.json has only full_attention_interval (no default assumed here)."""
    return ["linear_attention" if (i + 1) % interval else "full_attention" for i in range(n_layers)]


KIMI_LAYERS_DERIVED = {"formula": "layer i is full_attention if i + 1 is in linear_attn_config.full_attn_layers, linear_attention if in kda_layers",
                       "inputs": ["linear_attn_config"]}


def kimi_linear_layer_types(tc: dict) -> list[str] | None:
    """Kimi Linear / K3: the KDA and full-attention layer lists are 1-indexed (llama.cpp conversion/kimi_k3.py).
    None for other models, or when the two lists do not partition the layers."""
    lin = tc.get("linear_attn_config") or {}
    if tc.get("model_type") != "kimi_linear" or tc.get("layer_types"):
        return None
    full, kda = lin.get("full_attn_layers") or [], lin.get("kda_layers") or []
    n = tc.get("num_hidden_layers") or 0
    if sorted(full + kda) != list(range(1, n + 1)):
        return None
    return ["full_attention" if i + 1 in full else "linear_attention" for i in range(n)]


NEMOTRON_H_CONV_URL = ("https://github.com/ggml-org/llama.cpp/blob/a4e4ef8d00c417297e100ffa6a021b2f77b66663/"
                       "conversion/nemotron.py")
NEMOTRON_H_EXCERPT = ('# M: Mamba2, *: Attention, -: MLP ... E: Expert\n'
                      'pattern = self.hparams.get("hybrid_override_pattern") or self.hparams.get("layers_block_type")\n'
                      '_SSM_LAYER_TYPES = {"mamba", "linear_attention"}\n_ATTN_LAYER_TYPES = {"attention", "full_attention"}')
NEMOTRON_H_DERIVED = {"formula": "hybrid_override_pattern char M -> mamba, * -> attention, E -> moe, - -> mlp; "
                                 "layers_block_type names kept (linear_attention -> mamba, full_attention -> attention)",
                      "inputs": ["hybrid_override_pattern", "layers_block_type"]}
NEMOTRON_H_CHARS = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
NEMOTRON_H_NAMES = {"mamba": "mamba", "linear_attention": "mamba", "attention": "attention", "full_attention": "attention",
                    "moe": "moe", "mlp": "mlp"}
# transformers NemotronHConfig ignores a num_hidden_layers key and returns the pattern length; VL configs (llm_config) omit it.
NEMOTRON_H_CONFIG_URL = ("https://github.com/huggingface/transformers/blob/52bac5d0e0da56e26289c072f306877ff5870262/"
                         "src/transformers/models/nemotron_h/configuration_nemotron_h.py#L240-L245")
NEMOTRON_H_LAYERS_EXCERPT = "def num_hidden_layers(self) -> int:\n    return len(self.layers_block_type)"
# config.json keys of the Mamba2 state sizes, as llama.cpp's converter reads them (granite.py L469-470, L532-533; nemotron.py L470).
NEMOTRON_H_MAMBA_KEYS = ("mamba_num_heads", "mamba_head_dim", "ssm_state_size", "conv_kernel", "n_groups")


def nemotron_h_layer_types(tc: dict) -> list[str]:
    """Per-layer block kinds of a nemotron_h config, from hybrid_override_pattern (str) or layers_block_type (list).
    Raises ValueError on an unknown kind or a length that is not num_hidden_layers."""
    pattern = tc.get("hybrid_override_pattern") or tc.get("layers_block_type")
    if not pattern:
        raise ValueError("neither hybrid_override_pattern nor layers_block_type in config")
    table = NEMOTRON_H_CHARS if isinstance(pattern, str) else NEMOTRON_H_NAMES
    unknown = sorted({str(p) for p in pattern if p not in table})
    if unknown:
        raise ValueError(f"unknown block kinds {unknown}")
    if len(pattern) != tc.get("num_hidden_layers"):
        raise ValueError(f"{len(pattern)} block kinds for num_hidden_layers={tc.get('num_hidden_layers')}")
    return [table[p] for p in pattern]


def detect_attention(tc: dict) -> str:
    # DeepSeek-V4 / V4.1: 1 KV head, but K-only caches of a raw window + per-layer compressed entries, not MQA.
    if tc.get("compress_ratios"):
        return "compressed"
    if tc.get("kv_lora_rank") is not None:
        return "mla"
    if any(("sliding" in str(t)) or ("linear" in str(t)) for t in tc.get("layer_types") or []):
        return "hybrid"
    # nemotron_h: Mamba2 + attention (+ MoE/MLP) blocks; only a few layers cache KV.
    if tc.get("hybrid_override_pattern") or tc.get("layers_block_type"):
        return "hybrid"
    heads = tc.get("num_attention_heads")
    kv = tc.get("num_key_value_heads", heads)
    if heads is None:
        return "unknown"
    if kv == heads:
        return "mha"
    if kv == 1:
        return "mqa"
    return "gqa"


def head_dim_from_tensors(headers: list[dict], n_kv: int | None, n_heads: int | None = None) -> int | None:
    """Measure head_dim from the first layer's attention weights.

    k_proj: shape[0] = n_kv * head_dim. Fused qkv_proj (Phi-3/Phi-4): shape[0] = (n_heads + 2 * n_kv) * head_dim.
    """
    if not n_kv:
        return None
    k_pat = re.compile(r"(^|\.)layers\.0\.(self_attn|attention)\.(k_proj|wk|key)\.weight$")
    qkv_pat = re.compile(r"(^|\.)layers\.0\.(self_attn|attention)\.qkv_proj\.weight$")
    for header in headers:
        for name, info in header.items():
            # towers have their own layers.0 attention (Nemotron Omni: sound_encoder.encoder.layers.0.self_attn.k_proj)
            if name == "__metadata__" or VISION_TENSOR.search(name):
                continue
            if k_pat.search(name):
                rows, groups = info["shape"][0], n_kv
            elif n_heads and qkv_pat.search(name):
                rows, groups = info["shape"][0], n_heads + 2 * n_kv
            else:
                continue
            return rows // groups if rows % groups == 0 else None
    return None


def tensor_params(name: str, info: dict) -> int:
    """Parameters stored in one tensor. MXFP4 (gpt-oss) packs 2 fp4 values per U8 byte in *_blocks;
    the U8 *_scales are block scales, not parameters. This matches the Hub API count."""
    n = math.prod(info["shape"]) if info["shape"] else 1
    if info["dtype"] == "U8" and name.endswith("_blocks"):
        return 2 * n
    if info["dtype"] == "U8" and name.endswith("_scales"):
        return 0
    return n


# Pre-quantized checkpoints whose packing quantization_config names exactly; anything else stays a blocker.
#   modelopt (NVIDIA ModelOpt NVFP4): U8 *.weight holds two FP4 E2M1 values per byte; weight_scale (FP8 block scale),
#     weight_scale_2 and input_scale (F32 per-tensor) are scales, not parameters. FP8 layers in the same repo keep
#     F8 *.weight (1 per element) with F32 weight_scale/input_scale. modelopt_mixed (quant_algo MIXED_PRECISION) mixes
#     NVFP4 and FP8 layers in one repo with the same tensor names.
#   awq (AutoAWQ GEMM): I32 *.qweight packs 32 // bits values per element; qzeros and scales are not parameters.
#   gptq (GPTQModel / AutoGPTQ): I32 *.qweight is [in // (32 // bits), out], packed along dim 0 (transposed against
#     torch [out, in]); qzeros, scales and g_idx are not parameters. Rewritten as *.weight [out, in].
#   fp8 + expert_dtype fp4 (DeepSeek-V4): I8 *.weight holds two FP4 E2M1 values per byte (inference/model.py: weight
#     [out, in//2] float4_e2m1fn_x2); every *.scale is the F8_E8M0 block scale of its *.weight. The Hub API counts I8 x2
#     and leaves the E8M0 scales out. NVIDIA's NVFP4 re-quant (nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) keeps the FP8
#     dense layers but stores experts the ModelOpt way: U8 *.weight (2 x FP4) with weight_scale, weight_scale_2 and
#     input_scale.
#   compressed-tensors, format pack-quantized (llm-compressor W4A16, e.g. Gemma 4 QAT *-w4a16-ct): I32 *.weight_packed
#     packs 32 // num_bits values per element; weight_scale, weight_zero_point, weight_g_idx and weight_shape (I64, the
#     unpacked shape) are not parameters. *.weight_packed is renamed *.weight so placement reads it like any weight.
#   compressed-tensors, format nvfp4-pack-quantized / mxfp4-pack-quantized (llm-compressor, e.g. ibm-granite
#     granite-4.2-*-nvfp4/-mxfp4): U8 *.weight_packed [out, in // 2] holds two FP4 E2M1 values per byte; weight_scale
#     (F8_E4M3 or U8 E8M0), weight_global_scale and input_global_scale are scales, not parameters.
# This matches the per-dtype counts the Hub API reports for these repos.
def ct_pack_bits(q: dict) -> int | None:
    """num_bits of a compressed-tensors pack-quantized config when every group agrees on 2, 4 or 8 bits, else None."""
    if q.get("quant_method") != "compressed-tensors" or q.get("format") != "pack-quantized":
        return None
    bits = {(g.get("weights") or {}).get("num_bits") for g in (q.get("config_groups") or {}).values()}
    return bits.pop() if len(bits) == 1 and bits <= {2, 4, 8} else None


def unpack_quantized(cfg: dict, headers: list[dict]) -> list[dict]:
    """Headers rewritten so element count = parameter count for known formats (dtype renamed, scales dropped)."""
    q = cfg.get("quantization_config") or text_config(cfg).get("quantization_config") or {}
    method = q.get("quant_method")
    if method in ("modelopt", "modelopt_mixed"):
        pack, suffix, drop = {"U8": 2}, "weight", {"weight_scale", "weight_scale_2", "input_scale"}
    elif method == "fp8" and (q.get("expert_dtype") or cfg.get("expert_dtype") or text_config(cfg).get("expert_dtype")) == "fp4":
        pack, suffix, drop = {"I8": 2, "U8": 2}, "weight", {"scale", "weight_scale", "weight_scale_2", "input_scale"}
    elif method == "awq" and q.get("bits") in (2, 4, 8):
        pack, suffix, drop = {"I32": 32 // q["bits"]}, "qweight", {"qzeros", "scales"}
    elif method == "gptq" and q.get("bits") in (2, 4, 8):
        pack, suffix, drop = {"I32": 32 // q["bits"]}, "qweight", {"qzeros", "scales", "g_idx"}
    elif method == "compressed-tensors" and q.get("format") in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        pack, suffix, drop = {"U8": 2}, "weight_packed", {"weight_scale", "weight_global_scale", "input_global_scale"}
    elif ct_pack_bits(q):
        pack, suffix, drop = {"I32": 32 // ct_pack_bits(q)}, "weight_packed", {"weight_scale", "weight_zero_point", "weight_g_idx", "weight_shape"}
    else:
        return headers
    out = []
    for header in headers:
        h = {}
        for name, info in header.items():
            last = name.rsplit(".", 1)[-1]
            if name != "__metadata__" and last in drop:
                continue
            f = pack.get(info.get("dtype")) if last == suffix else None
            if f and suffix == "weight_packed":
                name = name.removesuffix("_packed")
            if f and method == "gptq":
                h[name.removesuffix("qweight") + "weight"] = {**info, "dtype": f"gptq:{info['dtype']}",
                                                             "shape": [info["shape"][1], info["shape"][0] * f]}
                continue
            h[name] = {**info, "dtype": f"{method}:{info['dtype']}", "shape": [*info["shape"][:-1], info["shape"][-1] * f]} if f else info
        out.append(h)
    return out


def is_packed(name: str, info: dict) -> bool:
    """Packed storage whose element count is not the parameter count (MXFP4 is handled above)."""
    return info["dtype"] in PACKED_DTYPES and not (info["dtype"] == "U8" and name.endswith(("_blocks", "_scales")))


def count_params(headers: list[dict]) -> tuple[int, dict[str, int]]:
    by_dtype: dict[str, int] = {}
    for header in headers:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            by_dtype[info["dtype"]] = by_dtype.get(info["dtype"], 0) + tensor_params(name, info)
    return sum(by_dtype.values()), by_dtype


# Tensors a llama.cpp GGUF of the language model leaves out (vision/audio towers ship as a separate mmproj file;
# Gemma 4 also keeps embed_vision / embed_audio projections there: conversion/base.py TextModel.filter_tensors)
# and the multi-token-prediction head (kept by default by recent convert_hf_to_gguf.py, absent from older GGUFs).
# DeepSeek-V4.1 keeps its vision tower as vision.*, aligner.* and image_{start,end,newline} at the root; they go to the
# mmproj (llama.cpp conversion/deepseek41.py DeepseekV41VisionModel, conversion/deepseek.py filter_tensors).
# Gemma 4 unified (12B) keeps its patch embedder as vision_embedder.*; TextModel.filter_tensors drops any "vision_" name.
# Nemotron VL keeps its projector as mlp1.* / vision_projector.* at the root, Nemotron Omni its audio tower as
# sound_encoder.* / sound_projection.*; all go to the mmproj (llama.cpp a4e4ef8 conversion/nemotron.py L197, L301).
VISION_TENSOR = re.compile(r"(^|\.)(visual|vision_tower|vision_model|vision_embedder|multi_modal_projector|audio_tower|embed_vision|embed_audio)\."
                           r"|^(vision|aligner|mlp1|vision_projector|sound_encoder|sound_projection"
                           # Mistral native names (Mistral Large 4) and Kimi K3 (llama.cpp conversion/kimi_k3.py get_tensors skips mm_projector)
                           r"|vision_encoder|vision_language_adapter|patch_merger|pre_mm_projector_norm|mm_projector)\.|^image_(start|end|newline)$")
# mtp_dspark.*: Mistral Large 4 draft head, exported separately with --dspark (llama.cpp conversion/mistral4.py).
MTP_TENSOR = re.compile(r"^(model\.)?mtp\.|^mtp_dspark\.")


def is_mtp(name: str, nextn_from: int | None) -> bool:
    """mtp.* heads, or NextN blocks stored as layers.N with N >= num_hidden_layers (GLM-5.3: llama.cpp 1579b02
    src/models/glm5-next.cpp L79-80 is_nextn = i >= n_layer). nextn_from is None unless num_nextn_predict_layers > 0."""
    if MTP_TENSOR.search(name):
        return True
    m = LAYER_TENSOR.search(name) if nextn_from is not None else None
    return bool(m) and int(m.group(2)) >= nextn_from
# DeepSeek-V4.1 Engram n-gram tables (~197B params): llama.cpp writes them as one per_layer_token_embd marked
# TENSOR_READ_LAZY, which the default --lazy auto (mmap on, tensor > 4 GiB) leaves on disk and reads row by row
# (src/models/deepseek41.cpp, src/llama-model-loader.cpp lazy_read::add). Not in RAM/VRAM, not read whole per token.
# Qwen4 / Qwen3.8 PLE n-gram hash tables (layers.N.ple.ple_embedding.ngram_embedding.shard_K): the converter merges the
# shards into the same per_layer_token_embd, created TENSOR_READ_LAZY (llama.cpp 74e7f44 src/models/qwen4exp.cpp L217-218).
# shortcut: assumes mmap (the default); with --no-mmap or --lazy off llama.cpp loads the table into RAM.
LAZY_TENSOR = re.compile(r"(^|\.)layers\.\d+\.engram\.embed\.weight$|(^|\.)layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")


def split_params(headers: list[dict], nextn_from: int | None = None) -> tuple[int, int, int, int]:
    """(language, vision, mtp, lazy) parameter counts; language = everything that is none of the others."""
    lang = vis = mtp = lazy = 0
    for header in headers:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            n = tensor_params(name, info)
            if VISION_TENSOR.search(name):
                vis += n
            elif is_mtp(name, nextn_from):
                mtp += n
            elif LAZY_TENSOR.search(name):
                lazy += n
            else:
                lang += n
    return lang, vis, mtp, lazy


ROUTED_EXPERT = re.compile(r"\.experts\.")  # matches mlp.experts.N.* and fused mlp.experts.*, not shared_experts


def routed_expert_params(headers: list[dict], nextn_from: int | None = None) -> int:
    """Elements in the language model's routed-expert tensors (shared experts and the router are always active);
    experts in MTP/NextN heads and towers are not on the per-token decode path."""
    return sum(
        tensor_params(name, info)
        for header in headers for name, info in header.items()
        if name != "__metadata__" and ROUTED_EXPERT.search(name)
        and not (VISION_TENSOR.search(name) or is_mtp(name, nextn_from) or LAZY_TENSOR.search(name))
    )


LAYER_TENSOR = re.compile(r"(^|\.)layers\.(\d+)\.")
# DeepSeek-V4 / V4.1 name them embed.weight and head.weight at the root.
# Nemotron-H names it backbone.embeddings (llama.cpp a4e4ef8 gguf-py/gguf/tensor_mapping.py L26, "mamba-hf").
EMBED_TENSOR = re.compile(r"(^|\.)embed_tokens\.weight$|^(tok_embeddings|embed)\.weight$|^(language_model\.)?backbone\.embeddings\.weight$")
# Gemma 3n/4 Per-Layer Embeddings (llama.cpp c09e86b src/models/gemma4.cpp L66-68): embed_tokens_per_layer is an input
# tensor (CPU, read lazily from disk when > 4 GiB) that is never duplicated as the output; the PLE projection and its
# norm are created as layer 0 tensors.
PLE_TENSOR = re.compile(r"(^|\.)embed_tokens_per_layer\.weight$")
LAYER0_TENSOR = re.compile(r"(^|\.)per_layer_(model_projection|projection_norm)\.weight$|^lerope\.alpha$")  # lerope.alpha: Mistral Large 4 rope_freqs, layer 0
HEAD_TENSOR = re.compile(r"(^|\.)lm_head\.weight$|^(head|output)\.weight$")
# Qwen4 / Qwen3.8 (llama.cpp qwen4exp) have no final norm: the trunk's hyper_connection_mixer becomes output_hc_norm /
# _down / _up, LLM_TENSOR_LAYER_OUTPUT like output_norm (llama.cpp 74e7f44 src/llama-arch.cpp L1064-1066).
# Nemotron-H final norm is backbone.norm_f (tensor_mapping.py L114); VL repos prefix it with language_model.
OUTPUT_TENSOR = re.compile(r"^(model\.)?(language_model\.)?(norm\.weight|hyper_connection_mixer\.[a-z_]+\.weight|backbone\.norm_f\.weight)$"
                           r"|(^|\.)lm_head\.weight$|^(head|output)\.weight$"
                           # Kimi K3: final norm and the last attention residual (llama.cpp OUTPUT_RES_SCORE, LAYER_OUTPUT)
                           r"|^language_model\.model\.(norm|output_attn_res_norm|output_attn_res_proj)\.weight$")


def placement_params(headers: list[dict], n_layers: int, nextn_from: int | None = None) -> tuple[list[int], int, int, int, bool]:
    """Language-model params grouped as llama.cpp places them: (per repeating layer, input embedding, per-layer
    embedding table (Gemma 4, 0 if none), output layer = final norm + lm_head, lm_head present). Raises ValueError rather than guess at a tensor."""
    per = [0] * n_layers
    emb = ple = out = 0
    has_head = False
    for header in headers:
        for name, info in header.items():
            if name == "__metadata__" or VISION_TENSOR.search(name) or is_mtp(name, nextn_from) or LAZY_TENSOR.search(name):
                continue
            n = tensor_params(name, info)
            m = LAYER_TENSOR.search(name)
            if m:
                if int(m.group(2)) >= n_layers:
                    raise ValueError(f"tensor {name} beyond num_hidden_layers={n_layers}")
                per[int(m.group(2))] += n
            elif EMBED_TENSOR.search(name):
                emb += n
            elif PLE_TENSOR.search(name):
                ple += n
            elif LAYER0_TENSOR.search(name) and n_layers:
                per[0] += n
            elif OUTPUT_TENSOR.search(name):
                out += n
                has_head = has_head or bool(HEAD_TENSOR.search(name))
            else:
                raise ValueError(f"tensor {name} is not a layer, embedding or output tensor")
    if not emb or not all(per):
        raise ValueError("embedding or some layer has no tensors")
    return per, emb, ple, out, has_head


def build_profile(repo: str, sha: str, cfg: dict, headers: list[dict], api_total: int | tuple[int, ...] | None, supported: dict,
                  base: tuple[str, int] | None = None) -> dict:
    tc = text_config(cfg)
    headers = unpack_quantized(cfg, headers)
    derived_layer_types = False
    if tc.get("model_type") == "qwen3_next" and not tc.get("layer_types") and tc.get("full_attention_interval"):
        tc = {**tc, "layer_types": qwen3_next_layer_types(tc["num_hidden_layers"], tc["full_attention_interval"])}
        derived_layer_types = True
    nemotron_pattern = tc.get("hybrid_override_pattern") or tc.get("layers_block_type")
    derived_n_layers = tc.get("model_type") == "nemotron_h" and tc.get("num_hidden_layers") is None and bool(nemotron_pattern)
    if derived_n_layers:
        tc = {**tc, "num_hidden_layers": len(nemotron_pattern)}
    derived_kda = kimi_linear_layer_types(tc)
    if derived_kda:
        # DSA (Kimi K3.1): the converter asserts every full-attention layer owns an indexer.
        tc = {**tc, "layer_types": derived_kda, **{k: v for k, v in (tc.get("dsa_config") or {}).items() if k == "index_head_dim"}}
    attention = detect_attention(tc)
    cfg_url = f"{HUB}/{repo}/blob/{sha}/config.json"
    hdr_url = f"{HUB}/{repo}/tree/{sha}"
    notes: list[str] = []
    blockers: list[str] = []

    def fld(value, src=cfg_url, method="file_metadata", unit=None, note=None, excerpt=None):
        f = {"value": value, "method": method, "status": "provisional",
             "sources": [{"url": src, "retrieved_at": TODAY}]}
        if excerpt:
            f["sources"][0]["excerpt"] = excerpt[:300]
        if unit:
            f["unit"] = unit
        if note:
            f["note"] = note
        return f

    fields: dict[str, dict] = {}
    for key, out in (("num_hidden_layers", "num_hidden_layers"), ("hidden_size", "hidden_size"),
                     ("num_attention_heads", "num_attention_heads"), ("vocab_size", "vocab_size"),
                     ("torch_dtype", "torch_dtype"), ("tie_word_embeddings", "tie_word_embeddings"),
                     ("kv_lora_rank", "kv_lora_rank"), ("qk_rope_head_dim", "qk_rope_head_dim"),
                     ("index_head_dim", "index_head_dim"), ("compress_ratios", "compress_ratios"),
                     # Qwen4 QSA indexer (llama.cpp qwen4exp writes indexer_head_dim as its indexer key length).
                     ("indexer_head_dim", "index_head_dim"), ("indexer_compress_ratio", "indexer_compress_ratio"),
                     # GLM5-Next k-pool indexer (llama.cpp glm5-next: key | gate | pooled per token).
                     ("index_kpool", "index_kpool"), ("num_nextn_predict_layers", "num_nextn_predict_layers"),
                     # DeepSeek-V4.1: layers owning compressed KV (the rest read the nearest source before them).
                     ("kv_source_layer_ids", "kv_source_layer_ids"),
                     # Gated DeltaNet (linear_attention layers): sizes of the fixed per-sequence recurrent state.
                     ("linear_conv_kernel_dim", "linear_conv_kernel_dim"), ("linear_num_key_heads", "linear_num_key_heads"),
                     ("linear_key_head_dim", "linear_key_head_dim"), ("linear_num_value_heads", "linear_num_value_heads"),
                     ("linear_value_head_dim", "linear_value_head_dim"),
                     # Gemma 4: per-layer-type attention shape and KV sharing (engine/src/memory.ts).
                     ("global_head_dim", "global_head_dim"), ("num_global_key_value_heads", "num_global_key_value_heads"),
                     ("attention_k_eq_v", "attention_k_eq_v"), ("num_kv_shared_layers", "num_kv_shared_layers"),
                     # transformers >= 4.56 writes dtype instead of torch_dtype; vLLM keeps the Qwen3.5 GDN ssm state in mamba_ssm_dtype.
                     ("dtype", "torch_dtype"), ("mamba_ssm_dtype", "mamba_ssm_dtype")):
        if tc.get(key) is not None and out not in fields:
            fields[out] = fld(tc[key], excerpt=f"{key}: {tc[key]}")

    # KDA (GLM5-Next linear_attn_config): llama.cpp state = 3 (d_conv - 1) n_head head_dim conv + head_dim^2 n_head,
    # the Gated DeltaNet sizes with as many key heads as value heads (src/llama-hparams.cpp n_embd_r / n_embd_s).
    lin = tc.get("linear_attn_config")
    if isinstance(lin, dict) and all(lin.get(k) for k in ("num_heads", "head_dim", "short_conv_kernel_size")):
        ex = f"linear_attn_config: num_heads {lin['num_heads']}, head_dim {lin['head_dim']}, short_conv_kernel_size {lin['short_conv_kernel_size']}"
        note = "KDA state written as Gated DeltaNet sizes: key heads = value heads = num_heads, key/value head dim = head_dim."
        for out, val in (("linear_conv_kernel_dim", lin["short_conv_kernel_size"]), ("linear_num_key_heads", lin["num_heads"]),
                         ("linear_key_head_dim", lin["head_dim"]), ("linear_num_value_heads", lin["num_heads"]),
                         ("linear_value_head_dim", lin["head_dim"])):
            if out not in fields:
                f = fld(val, method="derived", excerpt=ex, note=note)
                f["derived_from"] = KDA_DERIVED
                fields[out] = f
    if tc.get("indexer_types") and any(t != "full" for t in tc["indexer_types"]):
        fields["indexer_types"] = fld(tc["indexer_types"], note="Only full layers cache indexer keys; shared layers reuse the previous full layer's top-k (llama.cpp filter_lid).")
    if tc.get("kv_source_layers"):
        fields["kv_source_layers"] = fld(tc["kv_source_layers"], note="Layer whose MLA cache each layer reads; only layers naming themselves hold KV.")
    if tc.get("model_type") == "glm_moe_dsa" and not tc.get("indexer_types") and (tc.get("max_position_embeddings") or 0) >= 1048576:
        blockers.append("glm_moe_dsa: indexer_types missing (llama.cpp fills the GLM-5.2 pattern); not guessing")
    if tc.get("model_type") == "kimi_linear" and not tc.get("layer_types"):
        blockers.append("kimi_linear: linear_attn_config does not split the layers into KDA and full attention; not guessing")
    if tc.get("dsa_config") and sorted(tc["dsa_config"].get("dsa_layers") or []) != sorted((tc.get("linear_attn_config") or {}).get("full_attn_layers") or []):
        blockers.append("kimi_linear: dsa_layers != full_attn_layers; indexer layers not modelled")

    # Multimodal configs keep tie_word_embeddings at the top level (the lm_head belongs to the outer model).
    if "tie_word_embeddings" not in fields and cfg.get("tie_word_embeddings") is not None:
        fields["tie_word_embeddings"] = fld(cfg["tie_word_embeddings"], excerpt=f"tie_word_embeddings: {cfg['tie_word_embeddings']}")

    heads = tc.get("num_attention_heads")
    if tc.get("num_key_value_heads") is not None:
        fields["num_key_value_heads"] = fld(tc["num_key_value_heads"], excerpt=f"num_key_value_heads: {tc['num_key_value_heads']}")
    elif heads is not None:
        fields["num_key_value_heads"] = fld(heads, note="Key absent in config; transformers default = num_attention_heads.")

    n_kv = fields.get("num_key_value_heads", {}).get("value")
    measured_hd = head_dim_from_tensors(headers, n_kv, heads)
    if attention == "mla" and not tc.get("head_dim"):
        pass  # MLA caches kv_lora_rank + qk_rope_head_dim; GLM5-Next writes head_dim 0 (k_proj there is a KDA layer's)
    elif tc.get("head_dim") is not None:
        fields["head_dim"] = fld(tc["head_dim"], excerpt=f"head_dim: {tc['head_dim']}")
        if measured_hd is not None and measured_hd != tc["head_dim"]:
            blockers.append(f"head_dim in config ({tc['head_dim']}) != k_proj tensor shape ({measured_hd})")
    elif measured_hd is not None:
        fields["head_dim"] = fld(measured_hd, src=hdr_url, note="Measured from layers.0 k_proj (rows / n_kv) or fused qkv_proj (rows / (n_heads + 2 n_kv)) shape in the safetensors header.")
    elif attention != "mla":
        blockers.append("head_dim missing from config and not measurable from tensor shapes")

    if tc.get("max_position_embeddings") is not None:
        fields["max_context"] = fld(tc["max_position_embeddings"], unit="tokens", excerpt=f"max_position_embeddings: {tc['max_position_embeddings']}")
    else:
        blockers.append("max_position_embeddings missing")

    if derived_n_layers:
        key = "hybrid_override_pattern" if tc.get("hybrid_override_pattern") else "layers_block_type"
        f = fld(tc["num_hidden_layers"], method="derived", excerpt=f"{key}: {json.dumps(tc[key])}",
                note="config.json has no num_hidden_layers; transformers NemotronHConfig takes the pattern length.")
        f["sources"].append({"url": NEMOTRON_H_CONFIG_URL, "retrieved_at": TODAY, "excerpt": NEMOTRON_H_LAYERS_EXCERPT})
        f["derived_from"] = {"formula": f"num_hidden_layers = len({key})", "inputs": [key]}
        fields["num_hidden_layers"] = f
    if derived_layer_types:
        f = fld(tc["layer_types"], method="derived", excerpt=f"full_attention_interval: {tc['full_attention_interval']}",
                note="config.json has no layer_types; derived exactly as transformers Qwen3NextConfig does.")
        f["sources"].append({"url": QWEN3_NEXT_CONFIG_URL, "retrieved_at": TODAY, "excerpt": QWEN3_NEXT_EXCERPT})
        f["derived_from"] = QWEN3_NEXT_DERIVED
        fields["layer_types"] = f
    elif derived_kda:
        f = fld(derived_kda, method="derived", excerpt=f"full_attn_layers: {tc['linear_attn_config']['full_attn_layers']}",
                note="config.json has no layer_types; linear_attn_config lists the KDA and full-attention layers, 1-indexed.")
        f["derived_from"] = KIMI_LAYERS_DERIVED
        fields["layer_types"] = f
    elif tc.get("layer_types"):
        fields["layer_types"] = fld(tc["layer_types"])
    use_sw = tc.get("use_sliding_window", True)
    if tc.get("sliding_window") and use_sw is not False:
        fields["sliding_window"] = fld(tc["sliding_window"], unit="tokens")

    for key in ("num_experts", "n_routed_experts", "num_local_experts"):
        if tc.get(key):
            fields["num_experts"] = fld(tc[key], excerpt=f"{key}: {tc[key]}")
            break
    for key in ("num_experts_per_tok", "top_k_experts", "num_experts_per_token"):  # Gemma 4: top_k_experts, Kimi: num_experts_per_token
        if tc.get(key):
            fields["num_experts_per_tok"] = fld(tc[key], excerpt=f"{key}: {tc[key]}")
            break

    if tc.get("model_type") == "nemotron_h":
        try:
            lt = nemotron_h_layer_types(tc)
            key = "hybrid_override_pattern" if tc.get("hybrid_override_pattern") else "layers_block_type"
            f = fld(lt, method="derived", excerpt=f"{key}: {json.dumps(tc[key])}",
                    note="config.json has no layer_types; one entry per block from the pattern, as llama.cpp's converter reads it.")
            f["sources"].append({"url": NEMOTRON_H_CONV_URL, "retrieved_at": TODAY, "excerpt": NEMOTRON_H_EXCERPT})
            f["derived_from"] = NEMOTRON_H_DERIVED
            fields["layer_types"] = f
        except ValueError as exc:
            blockers.append(f"nemotron_h: {exc}; not guessing the layer kinds")
        missing = [k for k in NEMOTRON_H_MAMBA_KEYS if tc.get(k) is None]
        if missing:
            blockers.append(f"nemotron_h: Mamba2 state sizes missing from config: {', '.join(missing)}")
        for key in NEMOTRON_H_MAMBA_KEYS:
            if tc.get(key) is not None:
                fields[key] = fld(tc[key], excerpt=f"{key}: {tc[key]}")
    if tc.get("model_type") == "qwen3_next" and not tc.get("layer_types"):
        blockers.append("qwen3_next: neither layer_types nor full_attention_interval in config (transformers defaults to 4); not guessing")
    # Byte-level models (Bolmo): local xLSTM encoder/decoder layers keep recurrent state the engine does not model,
    # and the global attention layers run on patches, not on the bytes context is counted in (modeling_bolmo.py).
    if tc.get("num_local_encoder_layers") or tc.get("num_local_decoder_layers"):
        blockers.append("byte-level model with local encoder/decoder layers (xLSTM state, patch-level KV): not modelled by the engine")
    # Gemma 4 cases the engine does not model; transformers would silently fill global_head_dim=512 if absent.
    if str(tc.get("model_type", "")).startswith("gemma4"):
        if tc.get("global_head_dim") is None:
            blockers.append("gemma4: global_head_dim missing (transformers defaults it to 512); not guessing")
        if not tc.get("layer_types"):
            blockers.append("gemma4: layer_types missing (transformers fills a 5:1 sliding/full pattern); not guessing")
        if tc.get("use_bidirectional_attention") == "all":
            blockers.append("gemma4: use_bidirectional_attention='all' changes the sliding window to window//2+1; not modelled")
    n_layers = tc.get("num_hidden_layers") or 0
    if n_layers and (tc.get("num_kv_shared_layers") or 0) >= n_layers:
        blockers.append("every layer reuses KV (assistant/drafter model): its cache belongs to the target model, not standalone")

    total, by_dtype = count_params(headers)
    if total:
        packed = {i["dtype"] for h in headers for n, i in h.items() if n != "__metadata__" and is_packed(n, i)}
        note = (f"Parameters by storage dtype (MXFP4 *_blocks and ModelOpt NVFP4 U8 *.weight count 2 per byte, "
                f"AWQ I32 *.qweight 32/bits per element; quantization scales and zero points excluded): {by_dtype}")
        if tc is not cfg:
            note += " Multimodal repo: includes non-language towers (e.g. vision encoder, projector), which are loaded too."
        fields["params_total"] = fld(total, src=hdr_url, note=note)
        n_main = tc.get("num_hidden_layers")
        nextn_from = n_main if tc.get("num_nextn_predict_layers") and n_main else None
        mtp_names = f"mtp.* and NextN blocks layers.N >= {nextn_from}" if nextn_from is not None else "mtp.*"
        lang, vis, mtp, lazy = split_params(headers, nextn_from)
        if vis or mtp or lazy:
            lazy_note = (f" and n-gram tables (DeepSeek-V4.1 *.engram.embed.weight, Qwen4 *.ngram_embedding.shard_K.weight; "
                         f"{lazy}), which llama.cpp reads lazily from disk (mmap, --lazy auto) instead of loading them") if lazy else ""
            fields["params_language"] = fld(lang, src=hdr_url, note=(
                f"params_total minus vision-tower tensors ({vis}), MTP-head tensors {mtp_names} ({mtp}){lazy_note}: "
                "the weights llama.cpp loads for the language model."))
        if mtp:
            dspark = str(tc.get("model_type", "")).startswith(("deepseek_v41", "mistral_large4"))
            fields["params_mtp"] = fld(mtp, src=hdr_url, note=(
                "DSpark speculative draft (mtp.*): llama.cpp converts it to a separate --dspark GGUF, never into the main one."
                if dspark else f"MTP head tensors ({mtp_names}); recent GGUF conversions include them."))
        tie = fields.get("tie_word_embeddings", {}).get("value")
        try:
            per, emb, ple, out, has_head = placement_params(headers, tc.get("num_hidden_layers") or 0, nextn_from)
            if tie is None or has_head == bool(tie):
                raise ValueError(f"tie_word_embeddings={tie} but lm_head.weight {'present' if has_head else 'absent'}")
            if sum(per) + emb + ple + out != (lang if (vis or mtp or lazy) else total):
                raise ValueError("layer + embedding + output params do not add up to the language params")
            place = "llama.cpp placement: embedding on CPU, layers.N on layer N's device, final norm + lm_head on the output layer's device."
            fields["params_per_layer"] = fld(per, src=hdr_url, unit="params", note=f"Sum of tensors named *layers.N.* per N (vision, mtp.* and lazily read Engram tables excluded). {place}")
            fields["params_embedding"] = fld(emb, src=hdr_url, unit="params", note="Tensor *embed_tokens.weight (embed.weight in DeepSeek-V4).")
            if ple:
                fields["params_embedding_per_layer"] = fld(ple, src=hdr_url, unit="params", note="Tensor *embed_tokens_per_layer.weight (Gemma 4 Per-Layer Embeddings): llama.cpp input tensor, on the CPU (read lazily from disk when > 4 GiB), never duplicated as the output.")
            fields["params_output"] = fld(out, src=hdr_url, unit="params", note="Final norm.weight + lm_head.weight (head.weight in DeepSeek-V4; no lm_head when tied).")
        except ValueError as exc:
            notes.append(f"No per-layer params (per-device weights unavailable): {exc}")
        if packed:
            blockers.append(f"packed dtypes {sorted(packed)} in headers: element count is not the parameter count")
        if api_total:
            api_total = min(api_total if isinstance(api_total, tuple) else (api_total,), key=lambda a: abs(total - a))
            diff = abs(total - api_total) / api_total * 100
            base_diff = abs(total - base[1]) / base[1] * 100 if base and base[1] else None
            if diff > 1 and base_diff is not None and base_diff <= 1:
                # The Hub's per-dtype counts of some re-quantized repos fit no packing reading; the unquantized base fits.
                notes.append(f"Hub API count {api_total} differs by {diff:.2f}%; header params agree with quantized base "
                             f"model {base[0]} (Hub API {base[1]}) within {base_diff:.3f}%.")
            elif diff > 1:
                blockers.append(f"header params {total} vs Hub API {api_total} differ by {diff:.2f}%")
            else:
                notes.append(f"Hub API parameter count agrees within {diff:.3f}%.")
    else:
        blockers.append("no safetensors headers found")

    n_exp, k = fields.get("num_experts", {}).get("value"), fields.get("num_experts_per_tok", {}).get("value")
    if n_exp and n_exp > 1:
        n_main = tc.get("num_hidden_layers")
        nextn_from = n_main if tc.get("num_nextn_predict_layers") and n_main else None
        routed = routed_expert_params(headers, nextn_from)
        if not (k and routed and total):
            blockers.append("MoE: cannot derive params_active (need num_experts_per_tok and routed-expert tensors)")
        else:
            # Decode reads the language weights only: towers (mmproj), MTP heads and lazily read tables stay out.
            lang = split_params(headers, nextn_from)[0]
            base = "params_language" if "params_language" in fields else "params_total"
            active = round(lang - routed + routed * k / n_exp)
            fields["params_active"] = fld(
                active, src=hdr_url, method="derived",
                note=f"{base} - routed + routed * k / E, with language routed-expert elements={routed} "
                     f"(tensors named *.experts.*, not in towers or MTP heads), k={k}, E={n_exp}.",
            )
            fields["params_active"]["derived_from"] = {
                "formula": f"{base} - routed_expert_params * (1 - num_experts_per_tok / num_experts)",
                "inputs": [base, "num_experts", "num_experts_per_tok"],
            }

    engine_ok = attention in supported["attention"]
    model_type = tc.get("model_type") or cfg.get("model_type") or "unknown"
    if engine_ok and attention not in supported["standard_attention"] and model_type not in supported["model_types_with_golden_case"]:
        engine_ok = False
        notes.append(f"Non-standard attention ({attention}) on a model_type without a golden case: needs engine-engineer.")
    if not engine_ok:
        blockers.append(f"engine does not support attention={attention} for model_type={model_type}")

    status = "candidate" if blockers else "provisional"
    if status == "candidate":
        for f in fields.values():
            f["status"] = "candidate"
    return {
        "id": repo,
        "revision": sha,
        "status": status,
        "engine_supported": engine_ok,
        "architecture": {"model_type": model_type, "architectures": cfg.get("architectures", []), "attention": attention},
        "fields": fields,
        "notes": notes + [f"BLOCKER: {b}" for b in blockers],
    }


# ---------------------------------------------------------------- network commands

def check_task(repo: str, info: dict) -> None:
    """Scope: decoder LLMs only. Embedding/reranker repos share CausalLM architectures, so the Hub tag decides."""
    disc = load_policy()["datasets"]["models"]["discovery"]
    tags = disc.get("allowed_pipeline_tags") or [disc.get("pipeline_tag", "text-generation")]
    if info.get("pipeline_tag") not in tags:
        raise SystemExit(f"{repo}: pipeline_tag={info.get('pipeline_tag')!r}, out of scope (only {tags})")


def profile(repo: str) -> dict:
    info = get_json(f"{HUB}/api/models/{urllib.parse.quote(repo, safe='/')}")
    check_task(repo, info)
    sha = info["sha"]
    cfg = get_json(f"{HUB}/{repo}/resolve/{sha}/config.json")
    files = [s["rfilename"] for s in info.get("siblings", [])]
    shards = sorted(f for f in files if f.endswith(".safetensors"))
    if "model.safetensors.index.json" in files:
        index = get_json(f"{HUB}/{repo}/resolve/{sha}/model.safetensors.index.json")
        shards = sorted(set(index["weight_map"].values()))
    headers = [safetensors_header(f"{HUB}/{repo}/resolve/{sha}/{s}") for s in shards]
    st = info.get("safetensors") or {}
    # Compare with the Hub's per-dtype "parameters", not its "total": "total" counts NVFP4 bytes once (per-dtype counts
    # them twice, like the headers) and is sometimes plain wrong (Qwen/WebWorld-32B: total 676864, BF16 32762123264).
    per_dtype = st.get("parameters") or {}
    api_total = sum(per_dtype.values()) or st.get("total")
    q = cfg.get("quantization_config") or text_config(cfg).get("quantization_config") or {}
    if api_total and per_dtype.get("U8") and q.get("quant_method") in ("modelopt", "modelopt_mixed"):
        # Some ModelOpt NVFP4 repos get U8 counted once per byte (Kimi-K3.1-Pro, Nemotron-3.5-Super-VL), others twice
        # (Qwen3.6-35B-A3B); either reading of the Hub's own numbers is accepted.
        api_total = (api_total, api_total + per_dtype["U8"])
    supported = load_json(ROOT / "engine" / "supported.json")
    # A re-quantized repo names its source as tag base_model:quantized:<repo>; its count is the fallback cross-check.
    bases = [t.split(":", 2)[2] for t in info.get("tags", []) if t.startswith("base_model:quantized:")]
    base = None
    if len(bases) == 1:
        bst = get_json(f"{HUB}/api/models/{urllib.parse.quote(bases[0], safe='/')}?expand[]=safetensors").get("safetensors") or {}
        base = (bases[0], sum((bst.get("parameters") or {}).values()) or bst.get("total"))
    return build_profile(repo, sha, cfg, headers, api_total, supported, base)


def in_scope_new(listed: dict[str, dict], existing: set[str], disc: dict) -> list[str]:
    """Repos not on file that policy wants: an allowed pipeline tag, repo created on or after released_on_or_after,
    most downloaded first (a run takes only the first N, so the popular ones must not wait behind the tail)."""
    tags = disc.get("allowed_pipeline_tags") or [disc.get("pipeline_tag", "text-generation")]
    since = str(disc.get("released_on_or_after") or "")
    # shortcut: uses the repo's own createdAt; policy dates a quant/fine-tune by its base model, which needs the model card.
    # MLX conversions, like GGUF ones, are quantized copies of a model profiled from its original repo.
    keep = [r for r, m in listed.items() if r not in existing and m.get("pipeline_tag") in tags
            and (m.get("createdAt") or "")[:10] >= since and m.get("library_name") != "mlx" and "mlx" not in (m.get("tags") or [])]
    return sorted(keep, key=lambda r: (-(listed[r].get("downloads") or 0), r))


def parked_repos(listed: dict[str, dict], existing: set[str], needs_slugs: set[str]) -> list[str]:
    """Repos with a reports/needs note but no record: a run already hit a blocker it cannot fix (no config.json,
    unsupported architecture, gated). Retry them only when named explicitly, after the tool or engine is fixed."""
    return sorted(r for r in listed if r not in existing and model_slug(r) in needs_slugs)


def discover() -> dict:
    pol = load_policy()["datasets"]["models"]
    disc = pol["discovery"]
    # One query per allowed tag: filter= takes a single tag, and profile accepts all of allowed_pipeline_tags.
    tags = disc.get("allowed_pipeline_tags") or [disc.get("pipeline_tag", "text-generation")]
    seen: dict[str, dict] = {}
    queries = [f"{HUB}/api/models?author={a}&sort=lastModified&direction=-1&limit={disc['per_author_limit']}&filter={tag}"
               for a in disc["authors"] for tag in tags]
    queries += [f"{HUB}/api/models?sort=downloads&direction=-1&limit={disc['top_downloads_limit']}&filter={tag}" for tag in tags]
    errors = []
    for q in queries:
        try:
            for m in get_json(q):
                rid = m.get("id") or m.get("modelId")
                if rid and "gguf" not in rid.lower():
                    seen.setdefault(rid, m)
        except urllib.error.URLError as exc:
            errors.append(f"{q}: {exc}")

    existing = {}
    for path in iter_data_files("models"):
        rec = load_json(path)
        newest = max((s["retrieved_at"] for f in rec["fields"].values() for s in f.get("sources", [])), default="1970-01-01")
        existing[rec["id"]] = {"revision": rec["revision"], "newest": newest}

    recheck_after = parse_duration(pol["slo"]["revision_recheck_every"])
    now = datetime.now(timezone.utc).date()
    parked = parked_repos(seen, set(existing), {p.stem for p in (ROOT / "reports" / "needs").glob("*.md")})
    new = in_scope_new(seen, set(existing) | set(parked), disc)
    recheck = sorted(r for r, e in existing.items()
                     if e["revision"] == "pending" or now - date.fromisoformat(e["newest"]) >= recheck_after)
    return {"new": new, "recheck": recheck, "parked": parked, "errors": errors}


def merge_new_fields(old: dict, new: dict) -> dict:
    """Same revision, reviewed record: keep every existing field (and its verified status and notes) untouched,
    add only fields the record lacks. New fields are provisional, so the record drops to provisional until promoted."""
    added = {k: f for k, f in new["fields"].items() if k not in old["fields"]}
    if not added:
        return old
    merged = {**old, "fields": {**old["fields"], **added}}
    if merged["status"] == "verified":
        merged["status"] = "provisional"
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    p = sub.add_parser("profile")
    p.add_argument("repo")
    p.add_argument("--write", action="store_true")
    args = ap.parse_args()

    if args.cmd == "discover":
        print(json.dumps(discover(), indent=2, ensure_ascii=False))
        return 0

    rec = profile(args.repo)
    out = json.dumps(rec, indent=2, ensure_ascii=False) + "\n"
    if args.write:
        path = DATA / "models" / f"{model_slug(args.repo)}.json"
        if path.exists():
            old = load_json(path)
            verified = [k for k, f in old.get("fields", {}).items() if f.get("status") == "verified"]
            if verified and old.get("revision") != rec["revision"]:
                print(f"refusing to overwrite verified fields {verified}; open a review PR instead", file=sys.stderr)
                return 2
            if verified:
                rec = merge_new_fields(old, rec)
                out = json.dumps(rec, indent=2, ensure_ascii=False) + "\n"
        path.write_text(out, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} status={rec['status']}")
    else:
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
