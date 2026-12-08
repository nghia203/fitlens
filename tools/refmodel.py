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
  sliding-window layers keep min(T, window) tokens; linear-attention layers keep no per-token KV
  Gemma 4: full_attention layers cache global_head_dim-wide heads, and num_global_key_value_heads of them when
    attention_k_eq_v (no v_proj, but K and V are both cached); the last num_kv_shared_layers layers cache nothing
  decode upper bound = bandwidth / (active weight bytes + KV bytes read per token)
  GGUF weights use params_language (no vision tower, no MTP head) when known, + params_mtp if the GGUF kept MTP
  llama.cpp per-device weights: CPU = embedding + its layers; output device += final norm + lm_head
    (tied: + a second copy of the embedding unless the output is on the CPU)
  Gated DeltaNet recurrent state (llama.cpp, f32, one slot per sequence, any context length):
    per linear layer = 4 bytes * [ (conv_kernel - 1) * (v_heads*v_dim + 2*k_heads*k_dim) + k_dim * v_heads*v_dim ]
"""
from __future__ import annotations

import bisect
import struct

# Bytes per KV element. q8_0 / q4_0 are llama.cpp block formats:
# q8_0 = 32 int8 + 1 fp16 scale = 34 bytes per 32 values; q4_0 = 16 + 2 = 18 bytes per 32.
KV_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "q8_0": 34 / 32,
    "q4_0": 18 / 32,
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
            # Linear attention (Gated DeltaNet) holds a fixed-size state, not a per-token KV cache.
            if "linear" in k:
                out.append("linear")
            elif "sliding" in k:
                out.append("sliding")
            elif "full" in k:
                out.append("full")
            else:
                raise EngineError(f"unknown layer type {k!r}")
        return out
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
    if indexer_dtype == "fp8_block128":
        blocks, rest = divmod(dim, 128)
        if rest:
            raise EngineError("fp8_block128 needs index_head_dim to be a multiple of 128")
        return float(dim * 1 + blocks * 4)  # 1-byte fp8 values, 4-byte fp32 scale per block
    if indexer_dtype not in KV_BYTES:
        raise EngineError(f"unknown indexer dtype {indexer_dtype!r}")
    return dim * KV_BYTES[indexer_dtype]


def kv_cache_bytes(model: dict, context_tokens: int, sequences: int = 1, kv_dtype: str = "f16",
                   indexer_dtype: str | None = None) -> float:
    return sum(l["kv_cache_bytes"] for l in layer_memory(model, context_tokens, sequences, kv_dtype, indexer_dtype))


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


def recurrent_state_bytes(model: dict, sequences: int = 1) -> float:
    """Fixed-size Gated DeltaNet state of all linear_attention layers, as llama.cpp allocates it (f32)."""
    linear_layers = _layer_kinds(model).count("linear")
    if not linear_layers:
        return 0.0
    names = ("linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim",
             "linear_num_value_heads", "linear_value_head_dim")
    missing = [n for n in names if model.get(n) is None]
    if missing:
        raise EngineError(f"linear_attention layers need {', '.join(missing)}")
    kernel, k_heads, k_dim, v_heads, v_dim = (model[n] for n in names)
    value_width = v_heads * v_dim
    conv = (kernel - 1) * (value_width + 2 * k_heads * k_dim)  # last kernel-1 inputs of q, k, v channels
    delta = k_dim * value_width                                # one k_dim x v_dim matrix per value head
    return float(linear_layers * (conv + delta) * 4 * max(1, sequences))


def layer_memory(model: dict, context_tokens: int, sequences: int = 1, kv_dtype: str = "f16",
                 indexer_dtype: str | None = None) -> list[dict]:
    """Per-layer split of kv_cache_bytes and recurrent_state_bytes (each total is the sum of this list).
    recurrent_state_bytes is None on linear layers when the Gated DeltaNet sizes are missing."""
    if kv_dtype not in KV_BYTES:
        raise EngineError(f"unknown kv dtype {kv_dtype!r}")
    kinds = _layer_kinds(model)
    owns = _owns_kv(model)
    index_bytes = indexer_key_bytes(model, indexer_dtype or kv_dtype)
    n_linear = kinds.count("linear")
    try:
        state_one = recurrent_state_bytes(model, sequences) / n_linear if n_linear else 0.0
    except EngineError:
        state_one = None
    window = model.get("sliding_window")
    out = []
    for i, kind in enumerate(kinds):
        if kind == "linear":
            out.append({"index": i, "kind": kind, "tokens_cached": 0, "kv_cache_bytes": 0.0, "recurrent_state_bytes": state_one})
            continue
        if not owns[i]:
            out.append({"index": i, "kind": kind, "tokens_cached": 0, "kv_cache_bytes": 0.0, "recurrent_state_bytes": 0.0})
            continue
        tokens = min(context_tokens, window) if (kind == "sliding" and window) else context_tokens
        per_token = kv_elems_per_token_per_layer(model, kind) * KV_BYTES[kv_dtype] + index_bytes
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


def device_kv_cache_bytes(model: dict, device, n_gpu_layers: int, tensor_split: list[float], context_tokens: int,
                          sequences: int = 1, kv_dtype: str = "f16", indexer_dtype: str | None = None) -> float:
    """KV cache held by one device: each offloaded layer keeps its cache on its own device."""
    if device != "cpu" and not (0 <= device < len(tensor_split)):
        raise EngineError(f"device {device!r} not in tensor_split")
    n = int(model["num_hidden_layers"])
    return sum(l["kv_cache_bytes"] for l in layer_memory(model, context_tokens, sequences, kv_dtype, indexer_dtype)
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
    if sum(per_layer) + model["params_embedding"] + model["params_output"] != gguf_params(model):
        raise EngineError("per-layer + embedding + output params must equal params_language (or params_total)")
    params = model["params_embedding"] if device == "cpu" else 0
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


def evaluate(case_input: dict, metric: str, efficiency: float | None = None) -> float:
    """Evaluate one golden-case input for the requested metric."""
    model = case_input["model"]
    ctx = case_input.get("context_tokens", 4096)
    seqs = case_input.get("sequences", 1)
    kv_dtype = case_input.get("kv_dtype", "f16")
    idx_dtype = case_input.get("indexer_dtype")
    if metric == "kv_cache_bytes":
        return kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype)
    if metric == "weights_bytes":
        return weights_bytes(gguf_params(model, case_input.get("include_mtp", False)), case_input["weight_bpw"])
    if metric == "recurrent_state_bytes":
        return recurrent_state_bytes(model, seqs)
    if metric in ("layer_kv_cache_bytes", "layer_recurrent_state_bytes"):
        layer = layer_memory(model, ctx, seqs, kv_dtype, idx_dtype)[case_input["layer_index"]]
        value = layer[metric.removeprefix("layer_")]
        if value is None:
            raise EngineError("linear_attention layer needs the Gated DeltaNet sizes")
        return value
    if metric == "device_kv_cache_bytes":
        return device_kv_cache_bytes(model, case_input["device"], case_input["n_gpu_layers"], case_input["tensor_split"],
                                     ctx, seqs, kv_dtype, idx_dtype)
    if metric == "device_weights_bytes":
        return device_weights_bytes(model, case_input["device"], case_input["n_gpu_layers"], case_input["tensor_split"],
                                    case_input["weight_bpw"])
    if metric == "active_weights_bytes":
        return weights_bytes(active_params(model), case_input["weight_bpw"])
    if metric == "decode_tokens_per_s":
        w = weights_bytes(active_params(model), case_input["weight_bpw"])
        kv = kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype)
        upper = decode_upper_bound_tps(w, kv, case_input["bandwidth_gbs"])
        if efficiency is None:
            raise EngineError("no efficiency factor available for this hardware/runtime/quant")
        return upper * efficiency
    raise EngineError(f"metric {metric!r} not implemented in reference model")
