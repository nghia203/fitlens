// FitLens memory and speed engine.
// Pure functions, no I/O, no UI imports. Runs in a Web Worker in the product.
// tools/refmodel.py is an independent Python implementation; CI fails if they disagree.

export type Attention = "mha" | "gqa" | "mqa" | "mla" | "hybrid";
export type KvDtype = "f32" | "f16" | "bf16" | "fp8" | "q8_0" | "q4_0";

export interface ModelShape {
  attention: Attention;
  num_hidden_layers: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  kv_lora_rank?: number;
  qk_rope_head_dim?: number;
  sliding_window?: number | null;
  layer_types?: string[];
  params_total?: number;
  params_active?: number;
  num_experts?: number;
  num_experts_per_tok?: number;
}

// llama.cpp block formats: q8_0 = 34 bytes / 32 values, q4_0 = 18 bytes / 32 values.
export const KV_BYTES: Record<KvDtype, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  fp8: 1,
  q8_0: 34 / 32,
  q4_0: 18 / 32,
};

export class EngineError extends Error {}

export function weightsBytes(params: number, bpw: number): number {
  if (!(params > 0) || !(bpw > 0)) throw new EngineError("params and bpw must be positive");
  return (params * bpw) / 8;
}

// Parameters whose weights are read for every decoded token. MoE models read only the routed
// experts, so params_total would overstate memory traffic (about 9x for Qwen3-30B-A3B).
export function activeParams(m: ModelShape): number {
  if (m.params_active != null) return m.params_active;
  if ((m.num_experts ?? 1) > 1) {
    throw new EngineError("MoE model needs params_active; params_total overstates bytes read per token");
  }
  if (m.params_total == null) throw new EngineError("params_total is required");
  return m.params_total;
}

function layerKinds(m: ModelShape): Array<"full" | "sliding"> {
  const n = m.num_hidden_layers;
  if (m.layer_types && m.layer_types.length) {
    if (m.layer_types.length !== n) throw new EngineError("layer_types length must equal num_hidden_layers");
    return m.layer_types.map((t) => (t.includes("sliding") ? "sliding" : "full"));
  }
  if (m.sliding_window && m.attention !== "hybrid") return Array(n).fill("sliding");
  return Array(n).fill("full");
}

export function kvElemsPerTokenPerLayer(m: ModelShape): number {
  if (m.attention === "mla") {
    if (m.kv_lora_rank == null || m.qk_rope_head_dim == null) {
      throw new EngineError("MLA model needs kv_lora_rank and qk_rope_head_dim");
    }
    return m.kv_lora_rank + m.qk_rope_head_dim;
  }
  if (m.head_dim == null) {
    throw new EngineError("head_dim is required; never infer it from hidden_size / num_heads");
  }
  let nKv: number | undefined;
  if (m.attention === "mha") nKv = m.num_attention_heads;
  else if (m.attention === "mqa") nKv = 1;
  else nKv = m.num_key_value_heads;
  if (nKv == null) throw new EngineError(`missing head count for attention=${m.attention}`);
  return 2 * nKv * m.head_dim;
}

export function kvCacheBytes(m: ModelShape, contextTokens: number, sequences = 1, kvDtype: KvDtype = "f16"): number {
  const bytes = KV_BYTES[kvDtype];
  if (bytes == null) throw new EngineError(`unknown kv dtype ${kvDtype}`);
  const per = kvElemsPerTokenPerLayer(m) * bytes;
  const win = m.sliding_window ?? null;
  let total = 0;
  for (const kind of layerKinds(m)) {
    const tokens = kind === "sliding" && win ? Math.min(contextTokens, win) : contextTokens;
    total += per * tokens;
  }
  return total * sequences;
}

export function decodeUpperBoundTps(activeWeightBytes: number, kvBytesRead: number, bandwidthGBs: number): number {
  if (!(bandwidthGBs > 0)) throw new EngineError("bandwidth must be positive");
  return (bandwidthGBs * 1e9) / (activeWeightBytes + kvBytesRead);
}

export interface Range {
  low: number;
  typical: number;
  high: number;
}

// Every user-facing number is a range. `relErr` comes from the measured golden-test error.
export function asRange(value: number, relErr: number): Range {
  return { low: value * (1 - relErr), typical: value, high: value * (1 + relErr) };
}
