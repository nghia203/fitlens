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
  decode upper bound = bandwidth / (active weight bytes + KV bytes read per token)
"""
from __future__ import annotations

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


def kv_elems_per_token_per_layer(model: dict) -> float:
    attn = model.get("attention", "gqa")
    if attn == "mla":
        for key in ("kv_lora_rank", "qk_rope_head_dim"):
            if model.get(key) is None:
                raise EngineError(f"MLA model needs {key}")
        return float(model["kv_lora_rank"] + model["qk_rope_head_dim"])
    if model.get("head_dim") is None:
        raise EngineError("head_dim is required; never infer it from hidden_size / num_heads")
    if attn == "mha":
        n_kv = model["num_attention_heads"]
    elif attn == "mqa":
        n_kv = 1
    elif attn in ("gqa", "hybrid"):
        n_kv = model["num_key_value_heads"]
    else:
        raise EngineError(f"attention type {attn!r} not supported by the reference model")
    return 2.0 * n_kv * model["head_dim"]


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
    if kv_dtype not in KV_BYTES:
        raise EngineError(f"unknown kv dtype {kv_dtype!r}")
    per = kv_elems_per_token_per_layer(model) * KV_BYTES[kv_dtype]
    per += indexer_key_bytes(model, indexer_dtype or kv_dtype)
    window = model.get("sliding_window")
    total = 0.0
    for kind in _layer_kinds(model):
        if kind == "linear":
            continue
        tokens = min(context_tokens, window) if (kind == "sliding" and window) else context_tokens
        total += per * tokens
    return total * sequences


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
        return weights_bytes(model["params_total"], case_input["weight_bpw"])
    if metric == "active_weights_bytes":
        return weights_bytes(active_params(model), case_input["weight_bpw"])
    if metric == "decode_tokens_per_s":
        w = weights_bytes(active_params(model), case_input["weight_bpw"])
        kv = kv_cache_bytes(model, ctx, seqs, kv_dtype, idx_dtype)
        upper = decode_upper_bound_tps(w, kv, case_input["bandwidth_gbs"])
        if efficiency is None:
            raise EngineError("no efficiency factor available for this hardware/runtime")
        return upper * efficiency
    raise EngineError(f"metric {metric!r} not implemented in reference model")
