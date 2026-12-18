// FitLens memory and speed engine.
// Pure functions, no I/O, no UI imports. Runs in a Web Worker in the product.
// tools/refmodel.py is an independent Python implementation; CI fails if they disagree.

// compressed = DeepSeek-V4 (deepseek_v4) and V4.1 (deepseek_v41_text): per-layer compress_ratios, see dsv4Layers.
export type Attention = "mha" | "gqa" | "mqa" | "mla" | "hybrid" | "compressed";
export type KvDtype = "f32" | "f16" | "bf16" | "fp8" | "q8_0" | "q5_1" | "q5_0" | "q4_1" | "q4_0" | "iq4_nl";

export interface ModelShape {
  attention: Attention;
  num_hidden_layers: number;
  num_attention_heads?: number;
  num_key_value_heads?: number;
  head_dim?: number;
  kv_lora_rank?: number;
  qk_rope_head_dim?: number;
  // DeepSeek Sparse Attention (deepseek_v32): the lightning indexer caches one extra key of this length per token per layer.
  index_head_dim?: number;
  // Qwen4 QSA (qwen4_*_text): the indexer pools keys in blocks of this many tokens; llama.cpp (qwen4exp) then caches
  // raw key | pooled key per token, 2 x index_head_dim, on the full_attention layers only.
  indexer_compress_ratio?: number;
  // GLM5-Next k-pool indexer (glm5_next_text): llama.cpp caches key | gate | pooled key per token, 3 x index_head_dim.
  index_kpool?: number;
  num_nextn_predict_layers?: number; // NextN/MTP blocks stored after the trunk (layers.N, N >= num_hidden_layers)
  // Per layer, "full" = owns an indexer key cache, "shared" = reuses the previous full layer's top-k and caches none
  // (glm_moe_dsa, mistral_large4_text). Absent: every attention layer owns one.
  indexer_types?: string[];
  // Mistral Large 4: layer whose MLA cache each layer reads; only layers that name themselves hold KV (indexer keys are never shared).
  kv_source_layers?: number[];
  // DeepSeek-V4: compression ratio per layer (0 = sliding window only, 4 = CSA + indexer, 128 = HCA).
  // config.json lists the MTP layers too; only the first num_hidden_layers entries are used.
  compress_ratios?: number[];
  // DeepSeek-V4.1 (ratios 0 / 2 / 1): only these layers own compressed KV; every other compressed layer reads the
  // latest source at or before it. Its presence selects the V4.1 layout in dsv4Layers.
  kv_source_layer_ids?: number[];
  sliding_window?: number | null;
  layer_types?: string[];
  // Gemma 4 (gemma4_text): full_attention layers use their own head size, and their own KV head count
  // when attention_k_eq_v (V = normed K, no v_proj; the cache still stores K and V).
  global_head_dim?: number;
  num_global_key_value_heads?: number | null;
  attention_k_eq_v?: boolean;
  // The last num_kv_shared_layers layers read the KV of an earlier layer of the same type and cache nothing.
  num_kv_shared_layers?: number;
  params_total?: number;
  // Language-model part of params_total (no vision tower, no MTP head): what a llama.cpp GGUF holds.
  params_language?: number;
  params_mtp?: number;
  params_active?: number;
  // Language-model parameters by llama.cpp placement: one entry per repeating layer, the input embedding
  // (always on the CPU) and the output layer (final norm + lm_head). They sum to params_language ?? params_total.
  params_per_layer?: number[];
  params_embedding?: number;
  // Gemma 4 Per-Layer Embeddings table: an input tensor, always on the CPU, never duplicated as the output (tied or not).
  params_embedding_per_layer?: number;
  params_output?: number;
  // Tied: no lm_head tensor; llama.cpp loads a second copy of the embedding as the output.
  tie_word_embeddings?: boolean;
  // Gated DeltaNet (linear_attention layers): sizes of the fixed per-sequence recurrent state.
  linear_conv_kernel_dim?: number;
  linear_num_key_heads?: number;
  linear_key_head_dim?: number;
  linear_num_value_heads?: number;
  linear_value_head_dim?: number;
  // Mamba2 layers (nemotron_h, layer_types "mamba"): config.json names. llama.cpp ssm_d_inner = mamba_num_heads * mamba_head_dim
  // (conversion/nemotron.py L470, not expand * hidden_size), ssm_n_group = n_groups (not n_group, the MoE group count).
  mamba_num_heads?: number;
  mamba_head_dim?: number;
  ssm_state_size?: number;
  conv_kernel?: number;
  n_groups?: number;
  // config.json dtype names ("bfloat16", "float32"). vLLM sizes the Gated DeltaNet state with them.
  torch_dtype?: string;
  mamba_ssm_dtype?: string;
  num_experts?: number;
  num_experts_per_tok?: number;
}

// llama.cpp block formats, 32 values per block (ggml-common.h): q8_0 34 bytes, q5_1 24, q5_0 22, q4_1 20, q4_0 and iq4_nl 18.
// The order is the KV choice list's: largest first.
export const KV_BYTES: Record<KvDtype, number> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  fp8: 1,
  q8_0: 34 / 32,
  q5_1: 24 / 32,
  q5_0: 22 / 32,
  q4_1: 20 / 32,
  q4_0: 18 / 32,
  iq4_nl: 18 / 32,
};

// Indexer key cache dtype. llama.cpp uses the main cache type (-ctk); vLLM always stores fp8 values
// plus one fp32 scale per 128 values ("fp8_block128"), whatever --kv-cache-dtype is.
export type IndexerDtype = KvDtype | "fp8_block128";

export function indexerBytesPerTokenPerLayer(m: ModelShape, dtype: IndexerDtype): number {
  const d = m.index_head_dim;
  if (d == null) return 0;
  // k-pool rows (llama.cpp indexer_kpool_row): Qwen4 QSA raw | pooled = 2, GLM5-Next key | gate | pooled = 3.
  const rows = (m.index_kpool ?? 0) > 1 ? 3 : (m.indexer_compress_ratio ?? 0) > 1 ? 2 : 0;
  if (rows) {
    // shortcut: llama.cpp layout only (src/llama-memory-hybrid-idx.cpp @74e7f44); vLLM's k-pool indexer cache is unmodelled.
    const bytes = dtype === "fp8_block128" ? undefined : KV_BYTES[dtype];
    if (bytes == null) throw new EngineError(`k-pool indexer cache needs a llama.cpp cache type, got ${dtype}`);
    return rows * d * bytes;
  }
  if (dtype === "fp8_block128") {
    if (d % 128 !== 0) throw new EngineError("fp8_block128 indexer cache needs index_head_dim divisible by 128");
    return d + (d / 128) * 4;
  }
  const bytes = KV_BYTES[dtype];
  if (bytes == null) throw new EngineError(`unknown indexer dtype ${dtype}`);
  return d * bytes;
}

export class EngineError extends Error {}

export function weightsBytes(params: number, bpw: number): number {
  if (!(params > 0) || !(bpw > 0)) throw new EngineError("params and bpw must be positive");
  return (params * bpw) / 8;
}

// Parameters stored in a llama.cpp GGUF. Multimodal repos ship the vision tower as a separate mmproj
// file; the MTP head is in the GGUF only when the converter kept it (default in recent convert_hf_to_gguf.py).
export function weightParams(m: ModelShape, includeMtp = false): number {
  const base = m.params_language ?? m.params_total;
  if (base == null) throw new EngineError("params_total is required");
  if (!includeMtp) return base;
  if (m.params_mtp == null) throw new EngineError("include_mtp needs params_mtp");
  return base + m.params_mtp;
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

type LayerKind = "full" | "sliding" | "linear" | "ffn";

// full/sliding attention layers cache K and V per token; linear layers keep a fixed-size per-sequence recurrent state
// instead (Gated DeltaNet in Qwen3.5/3.6, or Mamba2 in nemotron_h: both live in llama_memory_recurrent, f32, no per-token KV).
// nemotron_h "attention" layers are full attention (no sliding window); "moe"/"mlp" layers are feed-forward only and cache
// nothing (llama-model.cpp L3475-3481 @a4e4ef8: both filters require n_ff == 0).
function layerKind(t: string): LayerKind {
  if (t.includes("linear") || t === "mamba") return "linear";
  if (t.includes("sliding")) return "sliding";
  // GLM5-Next deepseek_sparse_attention, Mistral Large 4 indexed_attention: the layers hold the full MLA cache (+ indexer keys); the indexer only picks rows.
  if (t.includes("full") || t === "attention" || t === "deepseek_sparse_attention" || t === "indexed_attention") return "full";
  if (t === "moe" || t === "mlp") return "ffn";
  throw new EngineError(`unknown layer type ${t}`);
}

function layerKinds(m: ModelShape): LayerKind[] {
  const n = m.num_hidden_layers;
  if (m.layer_types && m.layer_types.length) {
    if (m.layer_types.length !== n) throw new EngineError("layer_types length must equal num_hidden_layers");
    return m.layer_types.map(layerKind);
  }
  // nemotron_h without its derived layer_types would count every layer (Mamba2, MoE) as full attention.
  if (m.mamba_num_heads != null) throw new EngineError("mamba_* sizes without layer_types: profile incomplete");
  if (m.sliding_window && m.attention !== "hybrid") return Array(n).fill("sliding");
  return Array(n).fill("full");
}

// `full`: the layer is a full_attention layer (Gemma 4 gives those global_head_dim / global KV heads).
export function kvElemsPerTokenPerLayer(m: ModelShape, full = false): number {
  if (m.attention === "compressed") throw new EngineError("compressed attention has no fixed KV per token: use layerMemory");
  if (m.attention === "mla") {
    if (m.kv_lora_rank == null || m.qk_rope_head_dim == null) {
      throw new EngineError("MLA model needs kv_lora_rank and qk_rope_head_dim");
    }
    return m.kv_lora_rank + m.qk_rope_head_dim;
  }
  const headDim = full && m.global_head_dim != null ? m.global_head_dim : m.head_dim;
  if (headDim == null) {
    throw new EngineError("head_dim is required; never infer it from hidden_size / num_heads");
  }
  let nKv: number | null | undefined;
  if (m.attention === "mha") nKv = m.num_attention_heads;
  else if (m.attention === "mqa") nKv = 1;
  else if (full && m.attention_k_eq_v && m.num_global_key_value_heads != null) nKv = m.num_global_key_value_heads;
  else nKv = m.num_key_value_heads;
  if (nKv == null) throw new EngineError(`missing head count for attention=${m.attention}`);
  return 2 * nKv * headDim;
}

export function kvCacheBytes(
  m: ModelShape,
  contextTokens: number,
  sequences = 1,
  kvDtype: KvDtype = "f16",
  indexerDtype: IndexerDtype = kvDtype,
  nUbatch?: number,
  swaFull = false,
  kvUnified = true,
): number {
  return layerMemory(m, contextTokens, sequences, kvDtype, indexerDtype, nUbatch, swaFull, kvUnified).reduce((s, l) => s + l.kv_cache_bytes, 0);
}

export interface LayerMemory {
  index: number;
  kind: LayerKind;
  // Tokens held per sequence: context for full, min(context, window) for sliding (llama.cpp: padded cells / sequences,
  // see layerMemory), 0 for linear, ffn and KV-shared layers.
  // compressed (DeepSeek-V4): raw window cells + compressed cells (V4.1: only on kv source layers); ratio 0 layers are "sliding", others "full".
  tokens_cached: number;
  // KV (+ DSA indexer keys) for all sequences.
  kv_cache_bytes: number;
  // Gated DeltaNet / Mamba2 (or DeepSeek-V4 compressor) state for all sequences; 0 for attention and ffn layers, null when the profile lacks the sizes.
  recurrent_state_bytes: number | null;
}

// llama.cpp's default -ub (common/common.h: int32_t n_ubatch = 512). Callers modelling llama.cpp pass it as nUbatch.
export const LLAMA_DEFAULT_N_UBATCH = 512;

// Per-layer view of kvCacheBytes and recurrentStateBytes (their totals are sums of this).
// nUbatch (llama.cpp -ub) given: sliding layers hold what llama_kv_cache_iswa allocates (llama-kv-cache-iswa.cpp L73
// @d264076), one unified stream for all sequences: GGML_PAD(min(C * S, window * S + n_ubatch), 256) cells.
// swaFull (llama.cpp --swa-full, needs nUbatch): size_swa = size_base (llama-kv-cache-iswa.cpp L76-80), so sliding layers
// hold the whole context like full layers. Not applied to DeepSeek-V4 (its raw window is a different cache).
// nUbatch absent: the idealised min(C, window) per sequence (what a runtime needs at least; vLLM-style).
// kvUnified = false (--no-kv-unified, needs nUbatch): one stream per sequence, each of n_ctx_seq = pad256(C) cells
// (llama-context.cpp L443-444); sliding streams hold pad256(min(n_ctx_seq, window + n_ubatch)) cells (llama-kv-cache-iswa.cpp L73).
// Not applied to DeepSeek-V4 (its own per-sequence cache).
export function layerMemory(
  m: ModelShape,
  contextTokens: number,
  sequences = 1,
  kvDtype: KvDtype = "f16",
  indexerDtype: IndexerDtype = kvDtype,
  nUbatch?: number,
  swaFull = false,
  kvUnified = true,
): LayerMemory[] {
  const bytes = KV_BYTES[kvDtype];
  if (bytes == null) throw new EngineError(`unknown kv dtype ${kvDtype}`);
  if (nUbatch != null && !(Number.isInteger(nUbatch) && nUbatch > 0)) throw new EngineError("n_ubatch must be a positive integer");
  if ((swaFull || !kvUnified) && nUbatch == null) throw new EngineError("swa_full and kv_unified are llama.cpp options: n_ubatch is required");
  if (m.attention === "compressed") {
    if (nUbatch == null) throw new EngineError("compressed attention (DeepSeek-V4) is llama.cpp-only: n_ubatch is required");
    return dsv4Layers(m, contextTokens, sequences, bytes, indexerDtype, nUbatch);
  }
  const kinds = layerKinds(m);
  const idx = indexerBytesPerTokenPerLayer(m, indexerDtype);
  // Per kind, computed only for kinds that occur (a full-only model may lack head_dim), as refmodel does.
  for (const a of [m.indexer_types, m.kv_source_layers]) {
    if (a && a.length !== kinds.length) throw new EngineError("indexer_types / kv_source_layers length must equal num_hidden_layers");
  }
  const per = (kind: "full" | "sliding", i: number) =>
    (m.kv_source_layers && m.kv_source_layers[i] !== i ? 0 : kvElemsPerTokenPerLayer(m, kind === "full") * bytes)
    + (m.indexer_types && m.indexer_types[i] !== "full" ? 0 : idx);
  const win = m.sliding_window ?? null;
  const ctxSeq = kvUnified ? contextTokens : pad256(contextTokens);
  const shared = m.num_kv_shared_layers ?? 0;
  // All layers shared = an assistant/drafter that reads the target model's cache; not a standalone model.
  if (shared >= kinds.length) throw new EngineError("num_kv_shared_layers covers every layer: KV lives in the target model");
  const firstShared = kinds.length - shared;
  return kinds.map((kind, index) => {
    if (kind === "ffn") return { index, kind, tokens_cached: 0, kv_cache_bytes: 0, recurrent_state_bytes: 0 };
    if (kind === "linear") {
      const rs = recurrentStatePerLayer(m, m.layer_types![index]);
      return { index, kind, tokens_cached: 0, kv_cache_bytes: 0, recurrent_state_bytes: rs == null ? null : rs * Math.max(1, sequences) };
    }
    if (index >= firstShared) return { index, kind, tokens_cached: 0, kv_cache_bytes: 0, recurrent_state_bytes: 0 };
    if (kind === "sliding" && win && nUbatch != null) {
      const cells = !kvUnified ? sequences * (swaFull ? ctxSeq : pad256(Math.min(ctxSeq, win + nUbatch)))
        : swaFull ? contextTokens * sequences : pad256(Math.min(contextTokens * sequences, win * sequences + nUbatch));
      return { index, kind, tokens_cached: sequences ? cells / sequences : 0, kv_cache_bytes: per(kind, index) * cells, recurrent_state_bytes: 0 };
    }
    const tokens = kind === "sliding" && win ? Math.min(contextTokens, win) : ctxSeq;
    return { index, kind, tokens_cached: tokens, kv_cache_bytes: per(kind, index) * tokens * sequences, recurrent_state_bytes: 0 };
  });
}

// KV the MTP (NextN draft head) context holds at runtime, on top of kvCacheBytes. llama.cpp runs it as a second context
// (LLAMA_CONTEXT_TYPE_MTP) whose cache holds only the nextn layers. Modelled for GLM5-Next only: the draft head is one DSA
// layer, cache = K-only MLA + k-pool indexer, same per-token size as a trunk DSA layer (llama-model.cpp LLM_ARCH_GLM5_NEXT).
// shortcut: assumes the MTP context uses the main n_ctx and -ctk/-ctv; other architectures throw, add them one by one.
export function mtpKvBytes(m: ModelShape, contextTokens: number, sequences = 1, kvDtype: KvDtype = "f16", indexerDtype: IndexerDtype = kvDtype): number {
  const n = m.num_nextn_predict_layers ?? 0;
  if (!(n > 0)) return 0;
  if (m.attention !== "mla" || !((m.index_kpool ?? 0) > 1)) throw new EngineError("MTP runtime KV is modelled for GLM5-Next only");
  const head = { ...m, num_hidden_layers: n, layer_types: undefined, indexer_types: undefined, kv_source_layers: undefined, sliding_window: undefined };
  return layerMemory(head, contextTokens, sequences, kvDtype, indexerDtype).reduce((s, l) => s + l.kv_cache_bytes, 0);
}

// DeepSeek-V4 / V4.1 as llama.cpp allocates it (llama_kv_cache_dsv4, src/llama-kv-cache-dsv4.cpp @c09e86b, same lines as @d264076).
// Every cache is K-only (dsv4_make_k_only L906: one latent vector is both K and V), 1 head, -ctk type,
// one stream per sequence (unified_raw = false, L1262). Per layer and sequence, with C = context and pad = GGML_PAD(x, 256):
//   raw window (every layer, L1273 + llama-kv-cache-iswa.cpp L73): pad(min(C, sliding_window + n_ubatch)) x head_dim
// V4 (ratios 0 / 4 / 128):
//   compressed (ratio r > 0, L1377-1388): pad(max(1, ceil(C / r))) x head_dim
//   indexer keys (r = 4 only, L1393): pad(max(1, ceil(C / 4))) x index_head_dim
//   compressor state, f32, context-independent (L989-991, L1400-1417), 2 tensors (kv, score) each:
//     r = 4: 8 x 2*head_dim + indexer 8 x 2*index_head_dim;  r = 128: 128 x head_dim
// V4.1 (kv_source_layer_ids given, ratios 0 / 2 / 1; L1280-1341, models/deepseek41.cpp L47-65):
//   only kv source layers own compressed cells, pad(max(1, ceil(C / r))) x (head_dim + index_head_dim) (index K stored
//   next to the KV, no separate indexer cache); other compressed layers read their source and hold the raw window only.
//   compressor state on kv sources only: 2 tensors of r x head_dim f32 (no overlap, no indexer compressor).
// shortcut: n_rs_seq = 0; upgrade when the UI exposes speculative decoding.
// shortcut: V4.1 on one device; a layer split adds a mirror of a source's cache on each other device that reads it (L1306-1330).
const pad256 = (x: number) => Math.ceil(x / 256) * 256;

function dsv4Layers(m: ModelShape, contextTokens: number, sequences: number, bytes: number, indexerDtype: IndexerDtype, nUbatch: number): LayerMemory[] {
  const { head_dim: d, sliding_window: win, compress_ratios: cr, num_hidden_layers: n, kv_source_layer_ids: src } = m;
  if (d == null || win == null || cr == null) throw new EngineError("compressed attention needs head_dim, sliding_window and compress_ratios");
  if (cr.length < n) throw new EngineError("compress_ratios is shorter than num_hidden_layers");
  const raw = pad256(Math.min(contextTokens, win + nUbatch));
  const s = Math.max(1, sequences);
  if (src) {
    if (m.index_head_dim == null) throw new EngineError("DeepSeek-V4.1 needs index_head_dim");
    const width = d + m.index_head_dim;
    let last = -1;
    return cr.slice(0, n).map((r, index) => {
      if (src.includes(index)) last = index;
      if (r !== 0 && r !== 1 && r !== 2) throw new EngineError(`compress ratio ${r} not supported (llama.cpp DeepSeek-V4.1: 0, 1, 2)`);
      if (r && (last < 0 || cr[last] !== r)) throw new EngineError(`layer ${index}: ratio ${r} without a kv source of the same ratio`);
      const own = r > 0 && last === index;
      const comp = own ? pad256(Math.max(1, Math.ceil(contextTokens / r))) : 0;
      return {
        index, kind: r ? "full" : "sliding", tokens_cached: raw + comp,
        kv_cache_bytes: (raw * d + comp * width) * bytes * sequences,
        recurrent_state_bytes: own ? 2 * r * d * 4 * s : 0,
      };
    });
  }
  return cr.slice(0, n).map((r, index) => {
    if (r !== 0 && r !== 4 && r !== 128) throw new EngineError(`compress ratio ${r} not supported (llama.cpp: 0, 4, 128)`);
    const comp = r ? pad256(Math.max(1, Math.ceil(contextTokens / r))) : 0;
    const idx = r === 4 ? indexerBytesPerTokenPerLayer(m, indexerDtype) : 0;
    if (r === 4 && m.index_head_dim == null) throw new EngineError("ratio-4 layers need index_head_dim");
    const state = r === 4 ? (8 * 2 * d + 8 * 2 * m.index_head_dim!) * 2 * 4 : r === 128 ? 128 * d * 2 * 4 : 0;
    return {
      index, kind: r ? "full" : "sliding", tokens_cached: raw + comp,
      kv_cache_bytes: ((raw + comp) * d * bytes + comp * idx) * sequences,
      recurrent_state_bytes: state * s,
    };
  });
}

// llama.cpp keeps the recurrent state of every linear layer in f32 (type_r = type_s = GGML_TYPE_F32),
// one slot per sequence, independent of context length (llama-memory-recurrent.cpp L113-115, llama-hparams.cpp L239 / L272 @a4e4ef8):
//   n_embd_r (conv)  (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
//   n_embd_s         ssm_d_state * ssm_d_inner
// Gated DeltaNet (conversion/qwen.py): d_conv = K, d_state = Dk, n_group = Hk, d_inner = Hv * Dv.
// Mamba2 (nemotron_h, conversion/nemotron.py + granite.py): d_conv = conv_kernel, d_state = ssm_state_size, n_group = n_groups,
//   d_inner = mamba_num_heads * mamba_head_dim.
// shortcut: assumes n_rs_seq = 0 (no speculative-decoding rollback snapshots, which multiply the state).
export function recurrentStateBytes(m: ModelShape, sequences = 1): number {
  // The compressor state does not depend on context or n_ubatch, so any value works here.
  if (m.attention === "compressed") return layerMemory(m, 1, sequences, "f16", "f16", LLAMA_DEFAULT_N_UBATCH).reduce((s, l) => s + l.recurrent_state_bytes!, 0);
  let total = 0;
  layerKinds(m).forEach((k, i) => {
    if (k !== "linear") return;
    const t = m.layer_types![i];
    const perLayer = recurrentStatePerLayer(m, t);
    if (perLayer == null) {
      throw new EngineError(t === "mamba"
        ? "mamba layers need mamba_num_heads, mamba_head_dim, ssm_state_size, conv_kernel, n_groups"
        : "linear_attention layers need linear_conv_kernel_dim, linear_num_key_heads, linear_key_head_dim, linear_num_value_heads, linear_value_head_dim");
    }
    total += perLayer;
  });
  return total * Math.max(1, sequences);
}

// Bytes of one linear layer's state (layer type t) for one sequence, or null when the profile lacks the sizes.
function recurrentStatePerLayer(m: ModelShape, t: string): number | null {
  if (t === "mamba") {
    const { mamba_num_heads: h, mamba_head_dim: p, ssm_state_size: n, conv_kernel: k, n_groups: g } = m;
    if (h == null || p == null || n == null || k == null || g == null) return null;
    return ((k - 1) * (h * p + 2 * g * n) + n * h * p) * 4;
  }
  const { linear_conv_kernel_dim: k, linear_num_key_heads: hk, linear_key_head_dim: dk } = m;
  const { linear_num_value_heads: hv, linear_value_head_dim: dv } = m;
  if (k == null || hk == null || dk == null || hv == null || dv == null) return null;
  return ((k - 1) * (hv * dv + 2 * hk * dk) + dk * hv * dv) * 4;
}

export function decodeUpperBoundTps(activeWeightBytes: number, kvBytesRead: number, bandwidthGBs: number): number {
  if (!(bandwidthGBs > 0)) throw new EngineError("bandwidth must be positive");
  return (bandwidthGBs * 1e9) / (activeWeightBytes + kvBytesRead);
}

// Fitted per (runtime build, hardware kind, quant) from benchmarks by tools/accuracy.py.
export interface DecodeFit {
  a: number;
  b_s: number;
}

// Batch-1 decode: seconds/token = a * roofline seconds + b_s (a fixed per-token overhead on top of bandwidth).
export function decodeTps(activeWeightBytes: number, kvBytesRead: number, bandwidthGBs: number, fit: DecodeFit): number {
  return 1 / (fit.a / decodeUpperBoundTps(activeWeightBytes, kvBytesRead, bandwidthGBs) + fit.b_s);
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

// Measured error differs per component (KV follows runtime code exactly, weights depend on an average bpw),
// so callers may give one number for all parts or one per part.
export type Part = "weights" | "kv" | "recurrent";
export type RelErr = number | Record<Part, number>;
export const errFor = (r: RelErr, part: Part): number => (typeof r === "number" ? r : r[part]);
export function checkRelErr(r: RelErr): void {
  for (const e of typeof r === "number" ? [r] : Object.values(r)) {
    if (!(e >= 0 && e < 1)) throw new EngineError("relErr must be in [0, 1)");
  }
}
// Worst case: errors of the parts add up (low with low, high with high).
export function sumRanges(rs: Range[]): Range {
  return rs.reduce((a, r) => ({ low: a.low + r.low, typical: a.typical + r.typical, high: a.high + r.high }), { low: 0, typical: 0, high: 0 });
}
