"""Python reference implementation of the FitLens formulas.

The TypeScript engine (engine/src) is the product. This file is a second,
independent implementation: tools/accuracy.py runs both and fails if they
disagree. Keep it small and boring; never import from engine/.

Formulas follow the proposal ("Mô hình tính toán"):
  weights = P * bpw / 8
  KV (MHA/GQA/MQA) = 2 * L * n_kv * head_dim * bytes * T * S
  KV (MLA)         = L * (kv_lora_rank + qk_rope_head_dim) * bytes * T * S
  DSA indexer (deepseek_v32) adds index_head_dim keys per token per layer:
    llama.cpp stores them in the main cache type; vLLM stores fp8 + one fp32 scale per 128 ("fp8_block128")
  sliding-window layers keep min(T, window) tokens per sequence (idealised, when n_ubatch is not given);
    llama.cpp (n_ubatch given, unified KV): one SWA cache of GGML_PAD(min(T*S, window*S + n_ubatch), 256) cells
  linear-attention layers keep no per-token KV
  Gemma 4: full_attention layers cache global_head_dim-wide heads, and num_global_key_value_heads of them when
    attention_k_eq_v (no v_proj, but K and V are both cached); the last num_kv_shared_layers layers cache nothing
  decode upper bound = bandwidth / (active weight bytes + KV bytes read per token)
  decode (batch 1) seconds/token = a * (bytes read per token / bandwidth) + b_s, with (a, b_s) fitted per
    (runtime build, hardware kind, quant) from benchmarks: a fixed per-token overhead on top of the roofline
  GGUF weights use params_language (no vision tower, no MTP head) when known, + params_mtp if the GGUF kept MTP
  llama.cpp per-device weights: CPU = embedding + its layers; output device += final norm + lm_head
    (tied: + a second copy of the embedding unless the output is on the CPU)
  Gated DeltaNet recurrent state (llama.cpp, f32, one slot per sequence, any context length):
    per linear layer = 4 bytes * [ (conv_kernel - 1) * (v_heads*v_dim + 2*k_heads*k_dim) + k_dim * v_heads*v_dim ]
  Mamba2 recurrent state (nemotron_h "mamba" layers; llama.cpp @a4e4ef8, f32, one slot per sequence, any context length):
    d_inner = mamba_num_heads * mamba_head_dim
    per mamba layer = 4 bytes * [ (conv_kernel - 1) * (d_inner + 2 * n_groups * ssm_state_size) + ssm_state_size * d_inner ]
    nemotron_h "attention" layers are full attention; "moe" / "mlp" layers cache nothing
  DeepSeek-V4 (attention "compressed", llama.cpp llama_kv_cache_dsv4 @d264076), K-only caches, one per sequence:
    every layer: raw window of GGML_PAD(min(T, sliding_window + n_ubatch), 256) cells x head_dim (n_ubatch required)
    ratio r in compress_ratios (4 or 128): + GGML_PAD(max(1, ceil(T / r)), 256) cells x head_dim
    ratio 4 also: the same number of indexer-key cells x index_head_dim
    compressor state (f32, any context): 2 buffers (kv, score) of rows x width;
      r=4: 8 x 2*head_dim and indexer 8 x 2*index_head_dim; r=128: 128 x head_dim
  DeepSeek-V4.1 (kv_source_layer_ids present, ratios 0 / 2 / 1, same cache @c09e86b): raw window on every layer as above;
    a compressed layer reads the cache of the nearest kv source at or before it, so only kv sources hold
    GGML_PAD(max(1, ceil(T / r)), 256) cells x (head_dim + index_head_dim) (index keys live beside the latent);
    compressor state only on kv sources: 2 buffers of r x head_dim f32
  vLLM paged KV pool (e9316b5, full-attention-only models: one KV cache group):
    pool = ceil(memory * gpu_memory_utilization) - weights   (activations / CUDA graphs not modelled)
    block bytes = layers * block_size * kv_heads * (head + head_v) * dtype   (MLA: 1 head of 576, head_v = 0)
    usable blocks = pool // block bytes - 1 (null block); per user cdiv(prompt + output, block_size)
"""
from __future__ import annotations

import bisect
import math
import struct

# Bytes per KV element. The q* / iq4_nl types are llama.cpp blocks of 32 values (ggml-common.h): fp16 scale d, an fp16 min m
# for the *_1 types, 4 bytes of fifth bits for q5_*, then the packed values (8, 5 or 4 bits each).
_FP16, _QK = 2, 32
KV_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": (_FP16 + _QK) / _QK,
    "q5_1": (2 * _FP16 + 4 + _QK // 2) / _QK,
    "q5_0": (_FP16 + 4 + _QK // 2) / _QK,
    "q4_1": (2 * _FP16 + _QK // 2) / _QK,
    "q4_0": (_FP16 + _QK // 2) / _QK,
    "iq4_nl": (_FP16 + _QK // 2) / _QK,  # 4-bit indexes into a fixed non-linear table: same size as q4_0
}


class EngineError(ValueError):
    pass


def weights_bytes(params: float, bpw: float) -> float:
    if params <= 0 or bpw <= 0:
        raise EngineError("params and bpw must be positive")
    return params * bpw / 8


def active_params(model: dict) -> float:
    """Weights read per decoded token. A mixture-of-experts model only runs the experts its
    router picks, so using params_total for it would be wrong; refuse instead of guessing."""
    if model.get("params_active") is not None:
        return float(model["params_active"])
    if (model.get("num_experts") or 1) > 1:
        raise EngineError("MoE model needs params_active (refusing to fall back to params_total)")
    return float(model["params_total"])


def _layer_kinds(model: dict) -> list[str]:
    layers = int(model["num_hidden_layers"])
    kinds = model.get("layer_types")
    if kinds:
        if len(kinds) != layers:
            raise EngineError("layer_types length must equal num_hidden_layers")
        out = []
        for k in kinds:
            # Linear attention (Gated DeltaNet) and Mamba2 hold a fixed-size state, not a per-token KV cache.
            if "linear" in k or k == "mamba":
                out.append("linear")
            elif "sliding" in k:
                out.append("sliding")
            elif "full" in k or k in ("attention", "deepseek_sparse_attention", "indexed_attention"):  # GLM5-Next / Mistral Large 4 DSA layers: full MLA cache
                out.append("full")
            elif k in ("moe", "mlp"):  # nemotron_h feed-forward-only blocks: weights, no cache
                out.append("ffn")
            else:
                raise EngineError(f"unknown layer type {k!r}")
        return out
    if model.get("mamba_num_heads") is not None:
        raise EngineError("Mamba2 sizes but no layer_types: cannot tell mamba from attention layers")
    if model.get("sliding_window") and model.get("attention") != "hybrid":
        return ["sliding"] * layers
    return ["full"] * layers


def kv_elems_per_token_per_layer(model: dict, kind: str = "sliding") -> float:
    """K + V elements one attention layer caches per token. kind is the layer kind from _layer_kinds."""
    attn = model.get("attention", "gqa")
    if attn == "mla":
        for key in ("kv_lora_rank", "qk_rope_head_dim"):
            if model.get(key) is None:
                raise EngineError(f"MLA model needs {key}")
        return float(model["kv_lora_rank"] + model["qk_rope_head_dim"])
    is_full = kind == "full"
    head_dim = model.get("head_dim")
    if is_full and model.get("global_head_dim") is not None:
        head_dim = model["global_head_dim"]
    if head_dim is None:
        raise EngineError("head_dim is required; never infer it from hidden_size / num_heads")
    if attn == "mha":
        n_kv = model["num_attention_heads"]
    elif attn == "mqa":
        n_kv = 1
    elif attn in ("gqa", "hybrid"):
        n_kv = model["num_key_value_heads"]
        # HF Gemma4TextConfig: the global KV head count applies only when attention_k_eq_v is set.
        if is_full and model.get("attention_k_eq_v") and model.get("num_global_key_value_heads") is not None:
            n_kv = model["num_global_key_value_heads"]
    else:
        raise EngineError(f"attention type {attn!r} not supported by the reference model")
    return 2.0 * n_kv * head_dim


def _owns_kv(model: dict) -> list[bool]:
    """False for KV-shared layers (Gemma 4: the last num_kv_shared_layers reuse an earlier layer's cache)."""
    layers = int(model["num_hidden_layers"])
    shared = model.get("num_kv_shared_layers") or 0
    if shared >= layers:
        raise EngineError("every layer reuses KV: assistant/drafter model, its cache belongs to the target model")
    return [i < layers - shared for i in range(layers)]


def indexer_key_bytes(model: dict, indexer_dtype: str) -> float:
    """Bytes of the lightning-indexer key cache, per token, per layer (0 when the model has no indexer)."""
    dim = model.get("index_head_dim")
    if dim is None:
        return 0.0
    # llama.cpp k-pool indexer rows per token (indexer_kpool_row), main cache type:
    # GLM5-Next key | gate | pooled = 3 (llama-hparams.h default), Qwen4 QSA raw | pooled = 2 (qwen4exp.cpp).
    rows = 3 if (model.get("index_kpool") or 0) > 1 else 2 if (model.get("indexer_compress_ratio") or 0) > 1 else 0
    if rows:
        if indexer_dtype not in KV_BYTES:
            raise EngineError(f"k-pool indexer cache needs a llama.cpp cache type, got {indexer_dtype!r}")
        return float(rows * dim * KV_BYTES[indexer_dtype])
    if indexer_dtype == "fp8_block128":
        blocks, rest = divmod(dim, 128)
        if rest:
            raise EngineError("fp8_block128 needs index_head_dim to be a multiple of 128")
        return float(dim * 1 + blocks * 4)  # 1-byte fp8 values, 4-byte fp32 scale per block
    if indexer_dtype not in KV_BYTES:
        raise EngineError(f"unknown indexer dtype {indexer_dtype!r}")
    return dim * KV_BYTES[indexer_dtype]


def _pad256(n: int) -> int:
    return -(-n // 256) * 256


def _dsv4_layers(model: dict, context_tokens: int, sequences: int, kv_dtype: str, indexer_dtype: str,
                 n_ubatch: int) -> list[dict]:
    """DeepSeek-V4 per-layer memory (see module docstring); MTP entries past num_hidden_layers are ignored."""
    if model.get("kv_source_layer_ids") is not None:
        return _dsv41_layers(model, context_tokens, sequences, kv_dtype, n_ubatch)
    for key in ("head_dim", "sliding_window", "compress_ratios"):
        if model.get(key) is None:
            raise EngineError(f"compressed attention needs {key}")
    layers = int(model["num_hidden_layers"])
    ratios = model["compress_ratios"]
    if len(ratios) < layers:
        raise EngineError("compress_ratios shorter than num_hidden_layers")
    width = model["head_dim"]
    window_cells = _pad256(min(context_tokens, model["sliding_window"] + n_ubatch))
    out = []
    for i, ratio in enumerate(ratios[:layers]):
        if ratio not in (0, 4, 128):
            raise EngineError(f"compress ratio {ratio} not in llama.cpp's 0 / 4 / 128")
        comp_cells = _pad256(max(1, -(-context_tokens // ratio))) if ratio else 0
        per_seq = (window_cells + comp_cells) * width * KV_BYTES[kv_dtype]
        state = 0
        if ratio == 4:
            if model.get("index_head_dim") is None:
                raise EngineError("ratio-4 layers need index_head_dim")
            per_seq += comp_cells * indexer_key_bytes(model, indexer_dtype)
            state = 2 * 4 * (8 * 2 * width + 8 * 2 * model["index_head_dim"])
        elif ratio == 128:
            state = 2 * 4 * 128 * width
        out.append({"index": i, "kind": "full" if ratio else "sliding", "tokens_cached": window_cells + comp_cells,
                    "kv_cache_bytes": float(per_seq * sequences), "recurrent_state_bytes": float(state * max(1, sequences))})
    return out


def _dsv41_layers(model: dict, context_tokens: int, sequences: int, kv_dtype: str, n_ubatch: int) -> list[dict]:
    """DeepSeek-V4.1: compressed rows live only in the kv source layers (llama_kv_cache_dsv4 with is_v41)."""
    for key in ("head_dim", "sliding_window", "compress_ratios", "index_head_dim"):
        if model.get(key) is None:
            raise EngineError(f"DeepSeek-V4.1 needs {key}")
    n = int(model["num_hidden_layers"])
    ratios = list(model["compress_ratios"])[:n]
    if len(ratios) < n:
        raise EngineError("compress_ratios shorter than num_hidden_layers")
    sources = set(model["kv_source_layer_ids"])
    head, idx = model["head_dim"], model["index_head_dim"]
    elem = KV_BYTES[kv_dtype]
    window_cells = _pad256(min(context_tokens, model["sliding_window"] + n_ubatch))
    out, source = [], None
    for i, ratio in enumerate(ratios):
        if ratio not in (0, 1, 2):
            raise EngineError(f"compress ratio {ratio} not in llama.cpp's DeepSeek-V4.1 0 / 1 / 2")
        if i in sources:
            source = i
        if ratio and (source is None or ratios[source] != ratio):
            raise EngineError(f"layer {i}: ratio {ratio} without a kv source of the same ratio")
        owner = ratio > 0 and source == i
        cells = _pad256(max(1, -(-context_tokens // ratio))) if owner else 0
        out.append({"index": i, "kind": "full" if ratio else "sliding", "tokens_cached": window_cells + cells,
                    "kv_cache_bytes": float((window_cells * head + cells * (head + idx)) * elem * sequences),
                    "recurrent_state_bytes": float(2 * ratio * head * 4 * max(1, sequences) if owner else 0)})
    return out


def kv_cache_bytes(model: dict, context_tokens: int, sequences: int = 1, kv_dtype: str = "f16",
                   indexer_dtype: str | None = None, n_ubatch: int | None = None, swa_full: bool = False,
                   kv_unified: bool = True) -> float:
    return sum(l["kv_cache_bytes"] for l in layer_memory(model, context_tokens, sequences, kv_dtype, indexer_dtype, n_ubatch, swa_full, kv_unified))


def gguf_params(model: dict, include_mtp: bool = False) -> float:
    """Parameters inside a llama.cpp GGUF of the language model."""
    lang = model.get("params_language")
    if lang is None:
        lang = model["params_total"]
    if not include_mtp:
        return float(lang)
    if model.get("params_mtp") is None:
        raise EngineError("include_mtp requires params_mtp")
    return float(lang + model["params_mtp"])


def _mamba2_state(model: dict) -> int:
    """Elements of one Mamba2 layer's state for one sequence: conv window of x, B, C plus the SSM state per head."""
    names = ("mamba_num_heads", "mamba_head_dim", "ssm_state_size", "conv_kernel", "n_groups")
    missing = [n for n in names if model.get(n) is None]
    if missing:
        raise EngineError(f"mamba layers need {', '.join(missing)}")
    heads, head_dim, d_state, kernel, groups = (model[n] for n in names)
    d_inner = heads * head_dim
    conv = (kernel - 1) * (d_inner + 2 * groups * d_state)  # last kernel-1 columns of the x, B, C conv inputs
    ssm = d_state * d_inner                                  # one head_dim x d_state matrix per head
    return conv + ssm


def recurrent_state_bytes(model: dict, sequences: int = 1) -> float:
    """Fixed-size Gated DeltaNet state of all linear_attention layers, as llama.cpp allocates it (f32).
    Mamba2 layers (layer type "mamba") use _mamba2_state. DeepSeek-V4: the compressor state of every compressed layer instead."""
    if model.get("attention") == "compressed":
        return sum(l["recurrent_state_bytes"] for l in _dsv4_layers(model, 1, sequences, "f16", "f16", 1))  # state ignores n_ubatch
    n_mamba = (model.get("layer_types") or []).count("mamba")
    linear_layers = _layer_kinds(model).count("linear") - n_mamba
    mamba = n_mamba * _mamba2_state(model) * 4 * max(1, sequences) if n_mamba else 0.0
    if not linear_layers:
        return float(mamba)
    names = ("linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim",
             "linear_num_value_heads", "linear_value_head_dim")
    missing = [n for n in names if model.get(n) is None]
    if missing:
        raise EngineError(f"linear_attention layers need {', '.join(missing)}")
    kernel, k_heads, k_dim, v_heads, v_dim = (model[n] for n in names)
    value_width = v_heads * v_dim
    conv = (kernel - 1) * (value_width + 2 * k_heads * k_dim)  # last kernel-1 inputs of q, k, v channels
    delta = k_dim * value_width                                # one k_dim x v_dim matrix per value head
    return float(linear_layers * (conv + delta) * 4 * max(1, sequences) + mamba)


def layer_memory(model: dict, context_tokens: int, sequences: int = 1, kv_dtype: str = "f16",
                 indexer_dtype: str | None = None, n_ubatch: int | None = None, swa_full: bool = False,
                   kv_unified: bool = True) -> list[dict]:
    """Per-layer split of kv_cache_bytes and recurrent_state_bytes (each total is the sum of this list).
    recurrent_state_bytes is None on linear layers when the Gated DeltaNet sizes are missing."""
    if kv_dtype not in KV_BYTES:
        raise EngineError(f"unknown kv dtype {kv_dtype!r}")
    if n_ubatch is not None and (not isinstance(n_ubatch, int) or n_ubatch < 1):
        raise EngineError("n_ubatch must be a positive integer")
    if (swa_full or not kv_unified) and n_ubatch is None:
        raise EngineError("swa_full and kv_unified are llama.cpp options: n_ubatch is required")
    ctx_seq = context_tokens if kv_unified else _pad256(context_tokens)  # llama-context.cpp L443-444
    if model.get("attention") == "compressed":
        if n_ubatch is None:
            raise EngineError("DeepSeek-V4 compressed cache is a llama.cpp layout: give n_ubatch")
        return _dsv4_layers(model, context_tokens, sequences, kv_dtype, indexer_dtype or kv_dtype, n_ubatch)
    kinds = _layer_kinds(model)
    owns = _owns_kv(model)
    index_bytes = indexer_key_bytes(model, indexer_dtype or kv_dtype)
    # llama_kv_cache_dsa: shared-indexer layers cache no indexer keys; a layer reading another's MLA cache still owns its indexer.
    indexers = model.get("indexer_types") or ["full"] * len(kinds)
    sources = model.get("kv_source_layers") or list(range(len(kinds)))
    if len(indexers) != len(kinds) or len(sources) != len(kinds):
        raise EngineError("indexer_types / kv_source_layers must list every layer")
    n_linear = kinds.count("linear")
    try:
        state_one = recurrent_state_bytes(model, sequences) / n_linear if n_linear else 0.0
    except EngineError:
        state_one = None
    window = model.get("sliding_window")
    out = []
    types = model.get("layer_types") or []
    for i, kind in enumerate(kinds):
        if kind == "ffn":
            out.append({"index": i, "kind": kind, "tokens_cached": 0, "kv_cache_bytes": 0.0, "recurrent_state_bytes": 0.0})
            continue
        if kind == "linear":
            if types[i] == "mamba":
                try:
                    state = float(_mamba2_state(model) * 4 * max(1, sequences))
                except EngineError:
                    state = None
            else:
                state = state_one
            out.append({"index": i, "kind": kind, "tokens_cached": 0, "kv_cache_bytes": 0.0, "recurrent_state_bytes": state})
            continue
        if not owns[i]:
            out.append({"index": i, "kind": kind, "tokens_cached": 0, "kv_cache_bytes": 0.0, "recurrent_state_bytes": 0.0})
            continue
        per_token = kv_elems_per_token_per_layer(model, kind) * KV_BYTES[kv_dtype] if sources[i] == i else 0.0
        if indexers[i] == "full":
            per_token += index_bytes
        if kind == "sliding" and window and n_ubatch is not None:
            # llama_kv_cache_iswa, unified: every sequence shares one SWA stream
            # --swa-full: size_swa = size_base (llama-kv-cache-iswa.cpp L76-80), the whole context like a full layer
            if not kv_unified:  # --no-kv-unified: one stream of n_ctx_seq cells per sequence
                total_cells = sequences * (ctx_seq if swa_full else _pad256(min(ctx_seq, window + n_ubatch)))
            else:
                total_cells = (context_tokens * sequences if swa_full
                               else _pad256(min(context_tokens * sequences, window * sequences + n_ubatch)))
            out.append({"index": i, "kind": kind, "tokens_cached": total_cells / sequences if sequences else 0,
                        "kv_cache_bytes": per_token * total_cells, "recurrent_state_bytes": 0.0})
            continue
        tokens = min(context_tokens, window) if (kind == "sliding" and window) else ctx_seq
        out.append({"index": i, "kind": kind, "tokens_cached": tokens,
                    "kv_cache_bytes": per_token * tokens * sequences, "recurrent_state_bytes": 0.0})
    return out


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def layer_device(il: int, n_layer: int, n_gpu_layers: int, tensor_split: list[float]):
    """llama.cpp (--split-mode layer) device of layer il; il == n_layer is the output layer.
    Returns "cpu" or a GPU index. Split points are cumulative shares of tensor_split, in float32."""
    if n_layer <= 0 or n_gpu_layers < 0 or not tensor_split or any(x < 0 for x in tensor_split):
        raise EngineError("need n_layer > 0, n_gpu_layers >= 0 and non-negative tensor_split")
    first_gpu_layer = max(n_layer + 1 - n_gpu_layers, 0)
    gpu_layers = min(n_gpu_layers, n_layer + 1)
    if il < first_gpu_layer or il - first_gpu_layer >= gpu_layers:
        return "cpu"
    cumulative, running = [], _f32(0.0)
    for share in tensor_split:
        running = _f32(running + _f32(share))
        cumulative.append(running)
    count = len(tensor_split)
    points = [_f32(c / running) if running else _f32((k + 1) / count) for k, c in enumerate(cumulative)]
    pos = _f32((il - first_gpu_layer) / gpu_layers)
    return min(bisect.bisect_right(points, pos), count - 1)


def mtp_kv_cache_bytes(model: dict, context_tokens: int, sequences: int = 1, kv_dtype: str = "f16",
                       indexer_dtype: str | None = None) -> float:
    """KV of the MTP (NextN) draft-head context, GLM5-Next only: n_nextn DSA layers, K-only MLA + k-pool indexer
    (llama.cpp LLM_ARCH_GLM5_NEXT, LLAMA_CONTEXT_TYPE_MTP). Same per-token size as a trunk DSA layer with an indexer."""
    n = model.get("num_nextn_predict_layers") or 0
    if n <= 0:
        return 0.0
    if model.get("attention") != "mla" or not (model.get("index_kpool") or 0) > 1:
        raise EngineError("MTP runtime KV is modelled for GLM5-Next only")
    head = {k: v for k, v in model.items() if k not in ("layer_types", "indexer_types", "kv_source_layers", "sliding_window")}
    head["num_hidden_layers"] = n
    return sum(l["kv_cache_bytes"] for l in layer_memory(head, context_tokens, sequences, kv_dtype, indexer_dtype))


def device_kv_cache_bytes(model: dict, device, n_gpu_layers: int, tensor_split: list[float], context_tokens: int,
                          sequences: int = 1, kv_dtype: str = "f16", indexer_dtype: str | None = None,
                          n_ubatch: int | None = None, swa_full: bool = False,
                   kv_unified: bool = True) -> float:
    """KV cache held by one device: each offloaded layer keeps its cache on its own device."""
    if device != "cpu" and not (0 <= device < len(tensor_split)):
        raise EngineError(f"device {device!r} not in tensor_split")
    n = int(model["num_hidden_layers"])
    return sum(l["kv_cache_bytes"] for l in layer_memory(model, context_tokens, sequences, kv_dtype, indexer_dtype, n_ubatch, swa_full, kv_unified)
               if layer_device(l["index"], n, n_gpu_layers, tensor_split) == device)


def device_weights_bytes(model: dict, device, n_gpu_layers: int, tensor_split: list[float], bpw: float) -> float:
    """Weight bytes on one device under llama.cpp --split-mode layer.
    CPU always holds the input embedding; layer il goes to layer_device(il); the output layer (final norm + lm_head)
    goes to layer_device(n_layer). A tied model has no lm_head, so llama.cpp loads the embedding a second time
    on the output device (no copy when that device is the CPU). bpw is the whole-model average, used for every layer."""
    keys = ("params_per_layer", "params_embedding", "params_output", "tie_word_embeddings")
    missing = [k for k in keys if model.get(k) is None]
    if missing:
        raise EngineError(f"per-device weights need {', '.join(missing)} (refusing to split evenly)")
    if bpw <= 0:
        raise EngineError("bpw must be positive")
    if device != "cpu" and not (0 <= device < len(tensor_split)):
        raise EngineError(f"device {device!r} not in tensor_split")
    n = int(model["num_hidden_layers"])
    per_layer = model["params_per_layer"]
    if len(per_layer) != n:
        raise EngineError("params_per_layer length must equal num_hidden_layers")
    # Gemma 4 Per-Layer Embeddings: an input tensor (CPU) that llama.cpp never loads again as the output.
    ple = model.get("params_embedding_per_layer") or 0
    if sum(per_layer) + model["params_embedding"] + ple + model["params_output"] != gguf_params(model):
        raise EngineError("per-layer + embedding (+ per-layer embedding) + output params must equal params_language (or params_total)")
    params = model["params_embedding"] + ple if device == "cpu" else 0
    params += sum(p for il, p in enumerate(per_layer) if layer_device(il, n, n_gpu_layers, tensor_split) == device)
    if layer_device(n, n, n_gpu_layers, tensor_split) == device:
        params += model["params_output"]
        if model["tie_word_embeddings"] and device != "cpu":
            params += model["params_embedding"]
    return params * bpw / 8


def decode_upper_bound_tps(active_weight_bytes: float, kv_bytes_read: float, bandwidth_gbs: float) -> float:
    """Memory-bandwidth roofline for batch-1 decode (tokens/s)."""
    if bandwidth_gbs <= 0:
        raise EngineError("bandwidth must be positive")
    return bandwidth_gbs * 1e9 / (active_weight_bytes + kv_bytes_read)


def decode_tps(active_weight_bytes: float, kv_bytes_read: float, bandwidth_gbs: float, a: float, b_s: float) -> float:
    """Batch-1 decode: seconds/token = a * roofline seconds + b_s."""
    return 1 / (a / decode_upper_bound_tps(active_weight_bytes, kv_bytes_read, bandwidth_gbs) + b_s)


VLLM_KV_BYTES = {"f16": 2, "bf16": 2, "fp8": 1}
TORCH_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _tp_share(n: int, tp: int, name: str, replicate: bool = False) -> int:
    """Heads one GPU holds under vLLM tensor parallel; replicate: fewer heads than GPUs means one copied head per GPU."""
    if n >= tp or not replicate:
        if n % tp:
            raise EngineError(f"tensor_parallel_size {tp} does not divide {name} {n}")
        return n // tp
    if tp % n:
        raise EngineError(f"tensor_parallel_size {tp} does not divide {name} {n}")
    return 1


def _kv_heads(model: dict, kind: str) -> int:
    """KV heads one attention layer of this kind caches (whole model, before tensor parallel)."""
    attn = model.get("attention", "gqa")
    if attn == "mha":
        return model["num_attention_heads"]
    if attn == "mqa":
        return 1
    if kind == "full" and model.get("attention_k_eq_v") and model.get("num_global_key_value_heads") is not None:
        return model["num_global_key_value_heads"]
    return model["num_key_value_heads"]


def _vllm_gdn_state(model: dict, tp: int = 1) -> int:
    """One Gated DeltaNet layer's vLLM state on one GPU (no spec decode): conv in the model dtype, ssm in mamba_ssm_dtype.
    Tensor parallel splits the key and value heads, so conv channels and ssm both shrink by tp."""
    need = ("linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads", "linear_value_head_dim")
    if any(model.get(k) is None for k in need):
        raise EngineError("linear_attention layers need the Gated DeltaNet sizes")
    conv_b = TORCH_DTYPE_BYTES.get(model.get("torch_dtype"))
    ssm_b = TORCH_DTYPE_BYTES.get(model.get("mamba_ssm_dtype") or model.get("torch_dtype"))
    if conv_b is None or ssm_b is None:
        raise EngineError("Gated DeltaNet state needs torch_dtype (and mamba_ssm_dtype if config.json has it)")
    hk = _tp_share(model["linear_num_key_heads"], tp, "linear_num_key_heads")
    hv = _tp_share(model["linear_num_value_heads"], tp, "linear_num_value_heads")
    conv_channels = model["linear_key_head_dim"] * hk * 2 + model["linear_value_head_dim"] * hv
    conv = conv_channels * (model["linear_conv_kernel_dim"] - 1) * conv_b
    ssm = hv * model["linear_value_head_dim"] * model["linear_key_head_dim"] * ssm_b
    return conv + ssm


def vllm_concurrency(model: dict, weight_bpw: float, kv_dtype: str, memory_gb: float, gpu_memory_utilization: float,
                     block_size: int, users: int, prompt_tokens: int, output_tokens: int,
                     bandwidth_gbs: float | None = None, include_mtp: bool = False, tensor_parallel_size: int = 1) -> dict:
    """vLLM's paged KV pool, typical values only. With tensor parallel each GPU holds its share of the weights, KV heads
    and GDN state; the server has as many blocks as one GPU (all are the same), a block id spanning every GPU.

    Layers are bucketed by cache manager (full / sliding / mamba); buckets are cut into KV cache groups of
    group_size layers; one block id = group_size layer pages from a shared pool; a request holds blocks in every group.
    """
    if kv_dtype not in VLLM_KV_BYTES:
        raise EngineError(f"vLLM kv dtype {kv_dtype!r} not modelled")
    attn = model.get("attention", "gqa")
    if attn == "compressed":
        raise EngineError("DeepSeek-V4 compressed attention: vLLM cache layout not modelled")
    if attn == "mla" and kv_dtype == "fp8":
        raise EngineError("fp8_ds_mla layout not modelled")
    if model.get("index_head_dim") is not None or (model.get("num_kv_shared_layers") or 0) > 0:
        raise EngineError("DSA indexer / KV-shared layers: not modelled")
    kinds = _layer_kinds(model)
    if "ffn" in kinds or "mamba" in (model.get("layer_types") or []):
        raise EngineError("nemotron_h Mamba2 hybrid: vLLM cache layout not modelled")
    n_full, n_sw, n_lin = kinds.count("full"), kinds.count("sliding"), kinds.count("linear")
    if model.get("linear_conv_kernel_dim") is not None and n_lin == 0:  # Gated DeltaNet model without layer_types
        raise EngineError("linear_* fields but no linear_attention layer_types: incomplete profile")
    if n_full + n_sw == 0:
        raise EngineError("attention-free model not modelled")
    if attn == "mla" and (n_sw or n_lin):
        raise EngineError("MLA mixed with sliding / linear layers not modelled")
    if n_sw and n_lin:
        raise EngineError("sliding + linear layers together not modelled")
    tp = tensor_parallel_size
    if not isinstance(tp, int) or tp < 1:
        raise EngineError("tensor_parallel_size must be a positive integer")
    if tp > 1:
        if model.get("num_attention_heads") is None:
            raise EngineError("tensor parallel needs num_attention_heads")
        _tp_share(model["num_attention_heads"], tp, "num_attention_heads")
    dt = VLLM_KV_BYTES[kv_dtype]

    def rank_tok(kind: str) -> int:
        """KV bytes per token per layer on one GPU; the MLA latent is shared by all heads and never split."""
        elems = kv_elems_per_token_per_layer(model, kind)
        if attn == "mla" or tp == 1:
            return int(elems * dt)
        total = _kv_heads(model, kind)
        return int(elems // total * _tp_share(total, tp, "num_key_value_heads", replicate=True) * dt)

    tok_full = rank_tok("full") if n_full else 0
    tok_sw = rank_tok("sliding") if n_sw else 0
    if n_full and n_sw and tok_full != tok_sw:
        raise EngineError("full and sliding pages differ (padding / packed layout): not modelled")
    per_token = int(tok_full or tok_sw)
    bs = block_size
    window = model.get("sliding_window")
    if n_sw:
        if not window:
            raise EngineError("sliding layers need sliding_window")
        if bs % 16:
            raise EngineError("sliding window with block_size not a multiple of 16 not modelled")
    state = 0
    if n_lin:
        state = _vllm_gdn_state(model, tp)
        # attention block raised so that one attention page holds a whole GDN state (FA kernel 16, checkpoint 64)
        kernel = math.lcm(max(16, bs), 64)
        raised = kernel * _cdiv(state, kernel * per_token)
        raised = 16 * _cdiv(raised, 16)
        bs = max(bs, raised)
    page = bs * per_token  # the mamba page is padded to this
    counts = {k: c for k, c in (("full", n_full), ("sliding", n_sw), ("linear", n_lin)) if c}
    smallest, largest = min(counts.values()), max(counts.values())
    group_size = largest if largest < 1.5 * smallest else smallest
    groups = []  # (kind, layers)
    for kind, c in counts.items():
        g = _cdiv(c, group_size)
        groups += [(kind, len(range(i, c, g))) for i in range(g)]
    block_bytes = max(layers for _, layers in groups) * page

    params = model["params_total"] - (0 if include_mtp else (model.get("params_mtp") or 0))
    weights = params * weight_bpw / 8 / tp  # every tensor split evenly (norms / routers copied per GPU are ignored)
    # vLLM sizes from torch's total memory; a GPU's vendor "GB" is GiB.
    requested = math.ceil(memory_gb * (1 << 30) * gpu_memory_utilization)
    pool = requested - weights
    blocks = max(0, int(pool // block_bytes) - 1)
    tokens = prompt_tokens + output_tokens

    def held(kind: str) -> int:
        n = _cdiv(tokens, bs)
        if kind == "sliding":  # the last step has tokens-1 computed; tokens before (tokens-1) - (window-1) are freed
            return n - max(0, tokens - window) // bs
        if kind == "linear":  # running state + held resume state at the newest block boundary past the prompt
            resume_idx = (tokens - 1) // bs - 1
            return 2 if resume_idx >= prompt_tokens // bs else 1
        return n

    per_user = sum(held(kind) for kind, _ in groups)
    served = min(users, blocks // per_user)
    out = {"kv_pool_blocks": blocks, "users_served": served, "users_queued": users - served, "blocks_per_user": per_user,
           "block_size": bs}
    if bandwidth_gbs is not None:
        active = active_params(model) * weight_bpw / 8 / tp  # all GPUs read their shard at once
        kv_user = n_full * tokens * tok_full + n_sw * min(tokens, window or tokens) * tok_sw + n_lin * state
        out["decode_tokens_per_s_per_user"] = bandwidth_gbs * 1e9 / (active + max(1, served) * kv_user)
    return out


def evaluate(case_input: dict, metric: str) -> float:
    """Evaluate one golden-case input for the requested metric."""
    model = case_input["model"]
    ctx = case_input.get("context_tokens", 4096)
    seqs = case_input.get("sequences", 1)
    kv_dtype = case_input.get("kv_dtype", "f16")
    idx_dtype = case_input.get("indexer_dtype")
    ub = case_input.get("n_ubatch")  # llama.cpp -ub; None = idealised sliding window
    if metric == "kv_cache_bytes":
        return kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype, ub, case_input.get("swa_full", False), case_input.get("kv_unified", True))
    if metric == "mtp_kv_cache_bytes":
        return mtp_kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype)
    if metric == "weights_bytes":
        return weights_bytes(gguf_params(model, case_input.get("include_mtp", False)), case_input["weight_bpw"])
    if metric == "recurrent_state_bytes":
        return recurrent_state_bytes(model, seqs)
    if metric in ("layer_kv_cache_bytes", "layer_recurrent_state_bytes"):
        layer = layer_memory(model, ctx, seqs, kv_dtype, idx_dtype, ub, case_input.get("swa_full", False), case_input.get("kv_unified", True))[case_input["layer_index"]]
        value = layer[metric.removeprefix("layer_")]
        if value is None:
            raise EngineError("linear_attention layer needs the Gated DeltaNet sizes")
        return value
    if metric == "device_kv_cache_bytes":
        return device_kv_cache_bytes(model, case_input["device"], case_input["n_gpu_layers"], case_input["tensor_split"],
                                     ctx, seqs, kv_dtype, idx_dtype, ub, case_input.get("swa_full", False), case_input.get("kv_unified", True))
    if metric == "device_weights_bytes":
        return device_weights_bytes(model, case_input["device"], case_input["n_gpu_layers"], case_input["tensor_split"],
                                    case_input["weight_bpw"])
    if metric == "active_weights_bytes":
        return weights_bytes(active_params(model), case_input["weight_bpw"])
    if metric == "decode_tokens_per_s":
        w = weights_bytes(active_params(model), case_input["weight_bpw"])
        kv = kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype, ub)
        fit = case_input.get("decode_fit")
        if fit is None:
            raise EngineError("no decode fit available for this runtime/hardware/quant")
        return decode_tps(w, kv, case_input["bandwidth_gbs"], fit["a"], fit["b_s"])
    if metric.startswith("vllm_"):
        r = vllm_concurrency(model, case_input["weight_bpw"], kv_dtype, case_input["memory_gb"],
                             case_input["gpu_memory_utilization"], case_input.get("block_size", 64), case_input["users"],
                             case_input["prompt_tokens"], case_input["output_tokens"], case_input.get("bandwidth_gbs"),
                             case_input.get("include_mtp", False), case_input.get("tensor_parallel_size", 1))
        key = metric.removeprefix("vllm_")
        if key not in r:
            raise EngineError(f"metric {metric!r} needs bandwidth_gbs")
        return float(r[key])
    raise EngineError(f"metric {metric!r} not implemented in reference model")
