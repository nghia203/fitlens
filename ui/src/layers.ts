// View 4 "Bộ nhớ nằm ở đâu trong model?": pure view-model. Every byte comes from engine/src/memory.ts;
// buildLayers runs in the worker, the rest only formats.
import {
  asRange, EngineError, errFor, kvCacheBytes, layerMemory, LLAMA_DEFAULT_N_UBATCH, recurrentStateBytes, weightParams, weightsBytes,
  type KvDtype, type LayerMemory, type ModelShape, type Part, type Range, type RelErr,
} from "../../engine/src/memory.ts";
import { deviceMemory } from "../../engine/src/split.ts";
import { field, MAMBA_FIELDS, memoryDetails, rangeText, relErrInput, shapeOf, UNVERIFIED, type Config, type Detail, type Input, type UiData, type Unit } from "./fitbar.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Bộ nhớ nằm ở đâu trong model?", "Where does the memory sit in the model?");
export const NO_LAYER_WEIGHTS = () => t("Chưa có kích thước trọng số của từng layer: hồ sơ model chỉ có tổng, nên không chia đều và không ước đoán.", "No per-layer weight sizes yet: the model profile only has the total, so it is not split evenly or guessed.");
export const NO_RECURRENT = () => t("chưa có (hồ sơ model thiếu kích thước linear_*)", "not yet (the model profile lacks the linear_* sizes)");

export type LayerKind = LayerMemory["kind"];
export const KIND_LABEL = (): Record<LayerKind, string> => ({ full: t("full (toàn cục)", "full (global)"), sliding: t("sliding (cửa sổ trượt)", "sliding (window)"), linear: "linear", ffn: t("MoE/MLP (không cache)", "MoE/MLP (no cache)") });
export const KIND_LETTER: Record<LayerKind, string> = { full: "F", sliding: "S", linear: "L", ffn: "N" };

export type LayerConfig = Omit<Config, "hw">;
export interface LayersInput { model: ModelShape; weightBpw: number; kvDtype: KvDtype; contextTokens: number; sequences: number; nUbatch?: number; swaFull?: boolean; kvUnified?: boolean; nGpus?: number; relErr: RelErr }
// ratio: DeepSeek-V4 compress ratio of the layer (0 = sliding window only); undefined for other attention kinds.
export interface Layer { index: number; kind: LayerKind; tokens: number; kv: Range; recurrent: Range | null; ratio?: number }
// One GPU's share of the layers, with their KV and recurrent state (llama.cpp keeps them on the layer's device); null when unknown.
export interface GpuShare { gpu: number; layers: number[]; kv: Range; recurrent: Range | null }
export interface LayersResult { layers: Layer[]; weights: Range; kv: Range; recurrent: Range | null; max: number; gpus: GpuShare[] | null }

// Indexer dtype is left at the engine default (= kv dtype), as in engine/src/fit.ts used by the other views.
export function buildLayers(i: LayersInput): LayersResult {
  const range = (v: number, part: Part) => asRange(v, errFor(i.relErr, part));
  const layers = layerMemory(i.model, i.contextTokens, i.sequences, i.kvDtype, i.kvDtype, i.nUbatch, i.swaFull, i.kvUnified).map((l) => ({
    index: l.index, kind: l.kind, tokens: l.tokens_cached, kv: range(l.kv_cache_bytes, "kv"),
    ratio: i.model.attention === "compressed" ? i.model.compress_ratios?.[l.index] : undefined,
    recurrent: l.recurrent_state_bytes == null ? null : range(l.recurrent_state_bytes, "recurrent"),
  }));
  let rec: Range | null = null;
  try {
    rec = range(recurrentStateBytes(i.model, i.sequences), "recurrent");
  } catch (e) {
    if (!(e instanceof EngineError)) throw e; // linear_* sizes missing from the profile
  }
  return {
    layers,
    weights: range(weightsBytes(weightParams(i.model), i.weightBpw), "weights"),
    kv: range(kvCacheBytes(i.model, i.contextTokens, i.sequences, i.kvDtype, i.kvDtype, i.nUbatch, i.swaFull, i.kvUnified), "kv"),
    recurrent: rec,
    max: Math.max(...layers.map((l) => Math.max(l.kv.high, l.recurrent?.high ?? 0))), // bar scale
    // n identical GPUs, every layer on them (-ngl 999), split as llama.cpp does by default: in proportion to their memory, i.e. evenly.
    // The multi-GPU view's split (engine deviceMemory); a GPU left with no layer (more GPUs than layers) is not listed.
    gpus: (i.nGpus ?? 1) <= 1 ? null : deviceMemory(i.model, 999, Array<number>(i.nGpus!).fill(1), i.contextTokens, i.sequences, i.kvDtype, i.kvDtype, i.nUbatch, i.swaFull, i.kvUnified)
      .flatMap((x) => (x.device === "cpu" || !x.layers.length ? [] : [{ gpu: x.device, layers: x.layers, kv: range(x.kv_cache_bytes, "kv"),
        recurrent: x.recurrent_state_bytes == null ? null : range(x.recurrent_state_bytes, "recurrent") }])),
  };
}

export function layersInput(d: UiData, c: LayerConfig, nGpus = 1): LayersInput {
  const m = d.models.find((x) => x.id === c.model);
  const q = d.quants.find((x) => x.id === c.quant);
  if (!m || !q) throw new Error(t("cấu hình không có trong dữ liệu", "this setup is not in the data"));
  // shortcut: llama.cpp default -ub, see fitInput.
  return { model: shapeOf(m), weightBpw: q.entry.value as number, kvDtype: c.kv, contextTokens: c.ctx, sequences: c.seq, nUbatch: c.ub ?? LLAMA_DEFAULT_N_UBATCH, swaFull: c.swa, kvUnified: c.nku ? false : undefined, nGpus, relErr: d.relErr.value };
}

// One layer is orders of magnitude below the model total, so the prefix follows the size.
export function fmtBytes(bytes: number, unit: Unit): string {
  if (bytes === 0) return `0 ${unit}`;
  const base = unit === "GB" ? 1000 : 1024;
  const names = unit === "GB" ? ["kB", "MB", "GB"] : ["KiB", "MiB", "GiB"];
  let k = 2;
  while (k > 0 && bytes < base ** (k + 1)) k--;
  return `${(bytes / base ** (k + 1)).toFixed(1)} ${names[k]}`;
}
export const fmtSpan = (r: Range, unit: Unit): string =>
  r.high === 0 ? `0 ${unit}` : rangeText(fmtBytes(r.low, unit), fmtBytes(r.typical, unit), fmtBytes(r.high, unit));

// "GPU 0 · layer 0–20 · KV 2.9 GB": each GPU's layers (contiguous in llama.cpp's split) and the cache they keep there.
export function gpuText(r: LayersResult, unit: Unit): string[] {
  const linear = r.layers.some((l) => l.kind === "linear");
  return (r.gpus ?? []).map((g) => {
    const first = g.layers[0], last = g.layers[g.layers.length - 1];
    const state = !linear ? "" : ` · ${t("trạng thái hồi quy", "recurrent state")} ${g.recurrent ? fmtSpan(g.recurrent, unit) : t("chưa có", "none yet")}`;
    return `GPU ${g.gpu} · layer ${first === last ? first : `${first}–${last}`} · KV ${fmtSpan(g.kv, unit)}${state}`;
  });
}

export function rowText(l: Layer, unit: Unit): string {
  if (l.kind === "ffn") return t("không cache", "no cache");
  if (l.kind !== "linear") return `KV ${fmtSpan(l.kv, unit)}`;
  return `${t("hồi quy", "recurrent")} ${l.recurrent ? fmtSpan(l.recurrent, unit) : t("chưa có", "none yet")}`;
}

export function layerDetails(d: UiData, c: LayerConfig, r: LayersResult, index: number, unit: Unit): Detail[] {
  const m = d.models.find((x) => x.id === c.model)!;
  const l = r.layers[index];
  const total = memoryDetails(d, c, r.recurrent != null);
  const kinds = m.fields.layer_types?.value as string[] | undefined;
  const fields = (...names: string[]) => names.map((n) => field(m, n)).filter((x): x is Input => !!x);
  const type = fields("layer_types").map((x) => ({ ...x, name: `layer_types[${index}]`, value: kinds![index] }));
  const run: Input[] = [{ name: "sequences", value: String(c.seq) }, relErrInput(d)];
  // Gemma 4 full layers: own head_dim, and global KV heads when attention_k_eq_v (engine kvElemsPerTokenPerLayer).
  const full = l.kind === "full";
  const dim = full && m.fields.global_head_dim ? "global_head_dim" : "head_dim";
  const nKv = full && m.fields.attention_k_eq_v?.value && m.fields.num_global_key_value_heads?.value != null
    ? "num_global_key_value_heads" : m.attention === "mha" ? "num_attention_heads" : "num_key_value_heads";
  const heads = m.attention === "mla" ? ["kv_lora_rank", "qk_rope_head_dim"] : [nKv, dim];
  const perToken = m.attention === "mla" ? "(kv_lora_rank + qk_rope_head_dim)"
    : m.attention === "mqa" ? `2 × 1 × ${dim}` : `2 × ${nKv} × ${dim}`;
  const kpool = Number(m.fields.index_kpool?.value ?? 0) > 1;
  const qsa = !kpool && Number(m.fields.indexer_compress_ratio?.value ?? 0) > 1;
  const ownsIndexer = ((m.fields.indexer_types?.value as string[] | undefined)?.[index] ?? "full") === "full";
  const kvSource = (m.fields.kv_source_layers?.value as number[] | undefined)?.[index] ?? index;
  const idxTerm = !m.fields.index_head_dim || !ownsIndexer ? "" : kpool ? " + 3 × index_head_dim" : qsa ? " + 2 × index_head_dim" : " + index_head_dim";
  const nShared = Number(m.fields.num_kv_shared_layers?.value ?? 0);
  const shared = nShared > 0 && index >= r.layers.length - nShared;

  // DeepSeek-V4: engine dsv4Layers (llama.cpp llama_kv_cache_dsv4), one K-only latent vector per cell.
  const ratio = (m.fields.compress_ratios?.value as number[] | undefined)?.[index];
  // DeepSeek-V4.1: only kv source layers own compressed cells (head_dim + index_head_dim wide); others read the nearest source.
  const sources = m.fields.kv_source_layer_ids?.value as number[] | undefined;
  const src = sources && ratio ? Math.max(...sources.filter((s) => s <= index)) : undefined;
  const v41: Detail[] = m.attention !== "compressed" || !sources ? [] : [{
    title: t(`KV cache của layer ${index}: ${fmtSpan(l.kv, unit)}`, `KV cache of layer ${index}: ${fmtSpan(l.kv, unit)}`),
    formula: `kv = (pad256(min(context, sliding_window + ${c.ub ?? LLAMA_DEFAULT_N_UBATCH})) × head_dim`
      + `${src === index ? ` + pad256(ceil(context / r)) × (head_dim + index_head_dim)` : ""}) × bytes(kv_dtype) × sequences; r = compress_ratios[${index}] = ${ratio}`
      + `${!ratio ? t(" (0: chỉ có cửa sổ trượt)", " (0: sliding window only)") : src === index ? t(" (layer nguồn KV)", " (KV source layer)") : t(` (đọc cache nén của layer ${src}, không giữ ô nén riêng)`, ` (reads the compressed cache of layer ${src}, keeps no compressed cells of its own)`)}${t("; ô cache = ", "; cache cells = ")}${l.tokens}`,
    inputs: [{ name: `compress_ratios[${index}]`, value: String(ratio), status: m.fields.compress_ratios?.status, sources: m.fields.compress_ratios?.sources },
      ...fields("kv_source_layer_ids", "head_dim", "sliding_window", ...(src === index ? ["index_head_dim"] : [])),
      { name: "kv_dtype", value: c.kv, note: t("byte/phần tử theo engine KV_BYTES (định dạng khối llama.cpp)", "bytes per element from the engine's KV_BYTES (llama.cpp block formats)") },
      { name: "context_tokens", value: String(c.ctx) }, ...run],
    note: t("DeepSeek-V4.1 trong llama.cpp: mỗi ô giữ một vector latent dùng chung cho K và V; key của indexer nằm cạnh nó trong cùng ô. "
      + `Bộ nén (chỉ ở layer nguồn KV) giữ thêm trạng thái f32 cố định mỗi chuỗi: ${l.recurrent ? fmtSpan(l.recurrent, unit) : "0"} ở layer này. Chưa tính bảng Engram và đầu DSpark.`,
      "DeepSeek-V4.1 in llama.cpp: each cell holds one latent vector shared by K and V; the indexer's key sits beside it in the same cell. "
      + `The compressor (only on KV source layers) also keeps a fixed f32 state per sequence: ${l.recurrent ? fmtSpan(l.recurrent, unit) : "0"} on this layer. The Engram table and the DSpark head are not counted yet.`),
  }];
  const v4: Detail[] = m.attention !== "compressed" || sources ? v41 : [{
    title: t(`KV cache của layer ${index}: ${fmtSpan(l.kv, unit)}`, `KV cache of layer ${index}: ${fmtSpan(l.kv, unit)}`),
    formula: `kv = (pad256(min(context, sliding_window + 512)) + pad256(ceil(context / r))) × head_dim × bytes(kv_dtype) × sequences`
      + `${ratio === 4 ? " + pad256(ceil(context / 4)) × index_head_dim × bytes(kv_dtype) × sequences" : ""}; r = compress_ratios[${index}] = ${ratio}`
      + `${ratio ? "" : t(" (0: chỉ có cửa sổ trượt)", " (0: sliding window only)")}${t("; ô cache = ", "; cache cells = ")}${l.tokens}`,
    inputs: [{ name: `compress_ratios[${index}]`, value: String(ratio), status: m.fields.compress_ratios?.status, sources: m.fields.compress_ratios?.sources },
      ...fields("head_dim", "sliding_window", ...(ratio === 4 ? ["index_head_dim"] : [])),
      { name: "kv_dtype", value: c.kv, note: t("byte/phần tử theo engine KV_BYTES (định dạng khối llama.cpp)", "bytes per element from the engine's KV_BYTES (llama.cpp block formats)") },
      { name: "context_tokens", value: String(c.ctx) }, ...run],
    note: t("Mỗi ô giữ một vector latent dùng chung cho K và V (không nhân 2). llama.cpp làm tròn mỗi cache lên bội của 256 ô; cửa sổ thô = sliding_window + n_ubatch (mặc định 512). "
      + `Bộ nén giữ thêm trạng thái f32 cố định mỗi chuỗi: ${l.recurrent ? fmtSpan(l.recurrent, unit) : "0"} ở layer này, tính vào phần trạng thái hồi quy.`,
      "Each cell holds one latent vector shared by K and V (not times 2). llama.cpp rounds each cache up to a multiple of 256 cells; raw window = sliding_window + n_ubatch (default 512). "
      + `The compressor also keeps a fixed f32 state per sequence: ${l.recurrent ? fmtSpan(l.recurrent, unit) : "0"} on this layer, counted in the recurrent state.`),
  }];

  const kv: Detail = v4.length ? v4[0] : l.kind === "linear" || l.kind === "ffn"
    ? { title: t(`KV cache của layer ${index}: ${fmtSpan(l.kv, unit)}`, `KV cache of layer ${index}: ${fmtSpan(l.kv, unit)}`),
        formula: l.kind === "ffn" ? t("layer MoE/MLP chỉ có trọng số, không giữ K/V hay trạng thái: KV = 0", "MoE/MLP layers have weights only, no K/V or state: KV = 0") : t(`layer ${kinds![index]} không giữ K/V theo token: KV = 0`, `${kinds![index]} layers keep no per-token K/V: KV = 0`),
        inputs: type }
    : shared
    ? { title: t(`KV cache của layer ${index}: ${fmtSpan(l.kv, unit)}`, `KV cache of layer ${index}: ${fmtSpan(l.kv, unit)}`),
        formula: t("layer nằm trong num_kv_shared_layers layer cuối, dùng lại K/V của layer cùng loại phía trước: KV = 0", "the layer is among the last num_kv_shared_layers layers and reuses the K/V of an earlier layer of the same kind: KV = 0"),
        inputs: [...type, ...fields("num_kv_shared_layers", "num_hidden_layers")] }
    : { title: t(`KV cache của layer ${index}: ${fmtSpan(l.kv, unit)}`, `KV cache of layer ${index}: ${fmtSpan(l.kv, unit)}`),
        formula: `kv = (${kvSource === index ? perToken : t(`0 (đọc KV của layer ${kvSource})`, `0 (reads the KV of layer ${kvSource})`)}${idxTerm}) × bytes(kv_dtype) × tokens × sequences; tokens = ${l.kind === "sliding" ? (c.swa ? "context (llama.cpp --swa-full)" : c.nku ? `sequences × pad256(min(pad256(context), sliding_window + n_ubatch ${c.ub ?? LLAMA_DEFAULT_N_UBATCH})) / sequences (llama.cpp --no-kv-unified)` : `pad256(min(context × sequences, sliding_window × sequences + n_ubatch ${c.ub ?? LLAMA_DEFAULT_N_UBATCH})) / sequences (llama.cpp)`) : "context"} = ${l.tokens}`,
        inputs: [...type, ...fields(...heads, ...(l.kind === "sliding" ? ["sliding_window"] : []), "index_head_dim", "indexer_compress_ratio", "index_kpool", "indexer_types", "kv_source_layers"),
          { name: "kv_dtype", value: c.kv, note: t("byte/phần tử theo engine KV_BYTES (định dạng khối llama.cpp)", "bytes per element from the engine's KV_BYTES (llama.cpp block formats)") },
          { name: "context_tokens", value: String(c.ctx) }, ...run],
        note: !m.fields.index_head_dim ? undefined : !ownsIndexer
          ? t("Layer này dùng lại kết quả indexer của layer full phía trước nên không lưu key indexer.", "This layer reuses the indexer result of the previous full layer, so it stores no indexer keys.")
          : kpool
          ? t("Indexer k-pool (GLM5-Next): llama.cpp lưu khoá, gate và khoá gộp cho mỗi token, cùng kiểu với kv_dtype. Cách vLLM lưu chưa được mô hình hoá.", "Indexer k-pool (GLM5-Next): llama.cpp stores the key, the gate and the pooled key per token, in kv_dtype. How vLLM stores them is not modelled yet.")
          : qsa
          ? t("Indexer QSA (Qwen4): llama.cpp lưu khoá thô và khoá gộp cho mỗi token, cùng kiểu với kv_dtype. Cách vLLM lưu chưa được mô hình hoá.", "Indexer QSA (Qwen4): llama.cpp stores the raw key and the pooled key per token, in kv_dtype. How vLLM stores them is not modelled yet.")
          : t("Cache key của DSA indexer dùng cùng kiểu với kv_dtype (mặc định của engine).", "The DSA indexer's key cache uses kv_dtype (the engine's default).") };

  const mamba = kinds?.[index] === "mamba";
  const rec: Detail[] = l.kind !== "linear" ? [] : [{
    title: `${t("Trạng thái hồi quy của layer", "Recurrent state of layer")} ${index}: ${l.recurrent ? fmtSpan(l.recurrent, unit) : mamba ? t("chưa có (hồ sơ model thiếu kích thước Mamba2)", "not yet (the model profile lacks the Mamba2 sizes)") : NO_RECURRENT()}`,
    formula: mamba
      ? t("state = 4 × [(conv_kernel − 1) × (d_inner + 2 × n_groups × ssm_state_size) + ssm_state_size × d_inner] × sequences; d_inner = mamba_num_heads × mamba_head_dim (f32, không phụ thuộc context)", "state = 4 × [(conv_kernel − 1) × (d_inner + 2 × n_groups × ssm_state_size) + ssm_state_size × d_inner] × sequences; d_inner = mamba_num_heads × mamba_head_dim (f32, independent of context)")
      : t("state = 4 × [(K − 1) × (Hv × Dv + 2 × Hk × Dk) + Dk × Hv × Dv] × sequences (f32, không phụ thuộc context)", "state = 4 × [(K − 1) × (Hv × Dv + 2 × Hk × Dk) + Dk × Hv × Dv] × sequences (f32, independent of context)"),
    inputs: [...type, ...fields(...(mamba ? MAMBA_FIELDS : ["linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads", "linear_value_head_dim"])), ...run],
  }];

  const weights: Detail = {
    ...total.weights,
    title: t(`Trọng số: chưa có số theo layer. Tổng cả model: ${fmtSpan(r.weights, unit)}`, `Weights: no per-layer numbers yet. Whole model: ${fmtSpan(r.weights, unit)}`),
    note: [NO_LAYER_WEIGHTS(), total.weights.note].filter(Boolean).join(" "),
  };
  return [kv, ...rec, weights];
}

export function totalDetails(d: UiData, c: LayerConfig, r: LayersResult, unit: Unit) {
  const md = memoryDetails(d, c, r.recurrent != null);
  const name = (title: string, v: Range | null) => `${title}${t(", tổng cả model: ", ", whole model: ")}${v ? fmtSpan(v, unit) : NO_RECURRENT()}`;
  return {
    weights: { ...md.weights, title: name(t("Trọng số", "Weights"), r.weights) },
    kv: { ...md.kv, title: name("KV cache", r.kv) },
    recurrent: { ...md.recurrent, title: name(t("Trạng thái hồi quy", "Recurrent state"), r.recurrent) },
  };
}

export interface Experts { total: number; perToken: number | null; detail: Detail }
// Only from fields the profile actually has (candidates are already dropped from UI data).
export function experts(d: UiData, c: LayerConfig): Experts | null {
  const m = d.models.find((x) => x.id === c.model)!;
  const total = m.fields.num_experts?.value as number | undefined;
  if (!total || total < 2) return null;
  const perToken = (m.fields.num_experts_per_tok?.value as number | undefined) ?? null;
  return {
    total, perToken,
    detail: {
      title: `Expert: ${total} expert${perToken ? t(`, mỗi token dùng ${perToken}`, `s, ${perToken} per token`) : t(", chưa có số expert mỗi token", "s, experts per token not known yet")}`,
      formula: t("lưới = num_experts ô; số ô tô đặc = num_experts_per_tok", "grid = num_experts cells; filled cells = num_experts_per_tok"),
      inputs: ["num_experts", "num_experts_per_tok"].map((n) => field(m, n)).filter((x): x is Input => !!x),
      note: t("Mọi expert đều nằm trong bộ nhớ. Vị trí ô tô đặc chỉ minh hoạ số lượng: expert nào được chọn thay đổi theo từng token. Chưa có kích thước của từng expert.", "Every expert sits in memory. Where the filled cells are only shows how many: which experts are picked changes with every token. Per-expert sizes are not known yet."),
    },
  };
}

export function isUnverified(d: UiData, c: LayerConfig): boolean {
  const m = d.models.find((x) => x.id === c.model)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  return [m.status, q.entry.status, ...Object.values(m.fields).map((f) => f.status)].includes("provisional");
}

export function summary(r: LayersResult, unit: Unit, unverified: boolean): string {
  // DeepSeek-V4 layers are not "full attention": name them by compression (V4: CSA = ratio 4 with indexer, HCA = ratio 128).
  // DeepSeek-V4.1 (llama.cpp): ratio 2 fills the CSA slot, ratio 1 the HCA slot, both with the index key beside the latent.
  const kind: Record<number, string> = { 4: " + indexer (CSA)", 128: " (HCA)", 2: " (CSA, V4.1)", 1: " (HCA, V4.1)" };
  const label = (l: Layer) => l.ratio === undefined ? KIND_LABEL()[l.kind] : l.ratio === 0 ? t("chỉ cửa sổ trượt (không nén)", "sliding window only (no compression)") : `${t("nén", "compressed")} ${l.ratio}${kind[l.ratio] ?? ""}`;
  const count = (["full", "sliding", "linear", "ffn"] as const).flatMap((k) => {
    const n = new Map<string, number>();
    for (const l of r.layers) if (l.kind === k) n.set(label(l), (n.get(label(l)) ?? 0) + 1);
    return [...n].map(([name, c]) => `${c} ${name}`);
  }).join(", ");
  return `${r.layers.length} layer: ${count}${unverified ? t(` — dùng dữ liệu ${UNVERIFIED()}`, ` — uses ${UNVERIFIED()} data`) : ""}`;
}
