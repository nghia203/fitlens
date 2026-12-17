// View 1 "Kiểm tra cấu hình": pure view-model. Takes engine output + data records, returns what the SVG shows.
// No arithmetic on memory here beyond unit formatting; every byte count comes from engine/src/fit.ts.
import type { FitInput, FitResult, Verdict } from "../../engine/src/fit.ts";
import { LLAMA_DEFAULT_N_UBATCH, type KvDtype, type ModelShape, type Range, type RelErr as EngineRelErr } from "../../engine/src/memory.ts";
import type { Part } from "./theme.ts";
import { t } from "./i18n.ts";

export interface Source { url: string; title?: string; retrieved_at: string; excerpt?: string }
export interface Sourced { value: unknown; unit?: string; method: string; status: string; sources?: Source[]; note?: string }
export interface ModelRec { id: string; status: string; revision?: string; attention: ModelShape["attention"]; fields: Record<string, Sourced>; warning?: string }
export interface HardwareRec { id: string; name: string; vendor?: string; kind?: string; status: string; fields: Record<string, Sourced> }
export interface QuantRec { id: string; format?: string; measured_on?: string; entry: Sourced }
// value: one error for every part, or one per part (weights / kv / recurrent).
export interface RelErr { value: EngineRelErr; label: string; source: string }
// vllm: data/runtimes/vllm.json settings + code sources of data/golden/formula-vllm-*.json (view 6).
export interface VllmRec { version: string; status: string; settings: Record<string, Sourced>; code_sources: Source[] }
// decodeFits: seconds/token = a × roofline seconds + b_s, fitted by tools/accuracy.py per (runtime builds, hardware vendor + kind, quant) (view 7).
export interface DecodeFitRec {
  runtime: string; versions: string[]; vendor: string; hardware_kind: string; quant: string; a: number; b_s: number; samples: number;
  bandwidth_gbs: [number, number]; models: string[]; batches: number[]; gen_tokens: number[]; status: string; sources: Source[];
}
export interface SpeedRelErr { value: number; label: string; source: string }
export interface UiData {
  relErr: RelErr; models: ModelRec[]; hardware: HardwareRec[]; quants: QuantRec[]; vllm?: VllmRec | null;
  decodeFits?: DecodeFitRec[]; speedRelErr?: SpeedRelErr | null;
  // Shown model ids in Hugging Face trending order (Pages build only); the first one is the default model.
  trending?: string[];
  // English for the Vietnamese text above (notes, labels): Vietnamese text → English. See localize (i18n.ts).
  en?: Record<string, string>;
}

// ub = llama.cpp -ub (n_ubatch): sizes the padded sliding-window cache; absent = llama.cpp's default (512).
// ngpu = how many of `hw` (the fit view: identical GPUs, llama.cpp's layer split); absent = 1. Only fitGpus (gpugrid.ts) reads it.
export interface Config { model: string; hw: string; quant: string; kv: KvDtype; ctx: number; seq: number; ub?: number; swa?: boolean; nku?: boolean; ngpu?: number }
export const MAX_GPUS = 8;
// GPUs that llama.cpp can stack in one machine; unified memory (Apple, APUs) is one device.
const STACKABLE = ["discrete_gpu", "datacenter_gpu"];
export function gpuCount(d: UiData, c: Pick<Config, "hw" | "ngpu">): number {
  const h = d.hardware.find((x) => x.id === c.hw);
  return h && STACKABLE.includes(h.kind ?? "") ? Math.min(Math.max(1, Math.floor(c.ngpu ?? 1) || 1), MAX_GPUS) : 1;
}
export const parseUb = (q: URLSearchParams): number => (Number(q.get("ub")) >= 1 ? Math.floor(Number(q.get("ub"))) : LLAMA_DEFAULT_N_UBATCH);
// swa = llama.cpp --swa-full (URL ?swa=1): sliding layers keep the whole context.
export const parseSwa = (q: URLSearchParams): boolean => q.get("swa") === "1";
// nku = llama.cpp --no-kv-unified (URL ?nku=1): one KV stream per sequence.
export const parseNku = (q: URLSearchParams): boolean => q.get("nku") === "1";
export type Unit = "GB" | "GiB";

export interface Input { name: string; value: string; status?: string; sources?: Source[]; note?: string }
export interface Detail { title: string; formula: string; inputs: Input[]; note?: string }
export interface Segment { part: Part; label: string; from: number; to: number; text: string }
export interface View {
  title: string;
  verdict: Verdict;
  verdictText: string;
  scaleMax: number;
  capacity: number;
  band: Range; // total used, drawn as a faded band
  segments: Segment[];
  details: Record<Part, Detail>;
  unverified: boolean;
}

// Text constants are functions: the language is read when they are called (i18n.ts).
export const TITLE = () => t("Kiểm tra cấu hình", "Check a setup");
export const UNVERIFIED = () => t("chưa xác minh", "unverified");

// Record-level warning: a known data problem still under review, shown on every view until it is fixed.
// Fixed-state layers of the model: Gated DeltaNet (linear_attention) or Mamba2 (nemotron_h "mamba"); null = none.
export function recurrentLayers(m: ModelRec): "linear" | "mamba" | null {
  const types = (m.fields.layer_types?.value as string[] | undefined) ?? [];
  return types.includes("mamba") ? "mamba" : types.some((x) => x.includes("linear")) ? "linear" : null;
}
export const MAMBA_FIELDS = ["mamba_num_heads", "mamba_head_dim", "ssm_state_size", "conv_kernel", "n_groups"];

const VERDICT_TEXT = (): Record<Verdict, string> => ({
  fits: t("Chạy vừa", "Fits"),
  tight: t("Hơi sát, chưa chắc", "Tight, not sure"),
  no_fit: t("Không chạy vừa", "Doesn't fit"),
});

export function shapeOf(m: ModelRec): ModelShape {
  const v = Object.fromEntries(Object.entries(m.fields).map(([k, f]) => [k, f.value]));
  return { ...v, attention: m.attention } as ModelShape;
}

export function fitInput(d: UiData, c: Config): FitInput {
  const m = d.models.find((x) => x.id === c.model);
  const h = d.hardware.find((x) => x.id === c.hw);
  const q = d.quants.find((x) => x.id === c.quant);
  if (!m || !h || !q) throw new Error(t("cấu hình không có trong dữ liệu", "this setup is not in the data"));
  return {
    model: shapeOf(m),
    weightBpw: q.entry.value as number,
    kvDtype: c.kv,
    contextTokens: c.ctx,
    sequences: c.seq,
    nUbatch: c.ub ?? LLAMA_DEFAULT_N_UBATCH,
    swaFull: c.swa,
    kvUnified: c.nku ? false : undefined,
    memoryGb: h.fields.memory_gb.value as number,
    gpuMemoryFraction: h.fields.gpu_memory_fraction_default?.value as number | undefined,
    relErr: d.relErr.value,
  };
}

// A context above the model's max_context is cut to it; returns the note to show, "" when nothing changed.
export function clampContext(d: UiData, c: { model: string; ctx: number }): string {
  const max = d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined;
  if (!max || c.ctx <= max) return "";
  const note = t(` (context giảm còn ${max}, tối đa của model)`, ` (context cut to ${max}, the model's maximum)`);
  c.ctx = max;
  return note;
}

export function fmt(bytes: number, unit: Unit): string {
  const div = unit === "GB" ? 1e9 : 2 ** 30;
  return `${(bytes / div).toFixed(1)} ${unit}`;
}

// Typical value first, the low–high range after it; one number when the range collapses at this precision.
// The unit is written once when all three share it: "3.9 token/s (3.7 – 4.2)".
export function rangeText(low: string, typical: string, high: string): string {
  if (low === high) return typical;
  const unit = typical.includes(" ") ? typical.slice(typical.indexOf(" ")) : "";
  const bare = (x: string) => (unit && x.endsWith(unit) ? x.slice(0, -unit.length) : x);
  return unit && low.endsWith(unit) && high.endsWith(unit) ? `${typical} (${bare(low)} – ${bare(high)})` : `${typical} (${low} – ${high})`;
}

export function fmtRange(r: Range, unit: Unit): string {
  return rangeText(fmt(r.low, unit), fmt(r.typical, unit), fmt(r.high, unit));
}

export function field(rec: { fields: Record<string, Sourced> }, name: string): Input | null {
  const f = rec.fields[name];
  if (!f) return null;
  const value = Array.isArray(f.value) ? t(`[${f.value.length} mục]`, `[${f.value.length} items]`) : `${f.value}${f.unit ? " " + f.unit : ""}`;
  return { name, value, status: f.status, sources: f.sources, note: f.note };
}

// Model fields each KV formula branch in engine/src/memory.ts reads.
const KV_FIELDS: Record<string, string[]> = {
  mla: ["num_hidden_layers", "kv_lora_rank", "qk_rope_head_dim", "index_head_dim", "indexer_types", "kv_source_layers", "layer_types"],
  mha: ["num_hidden_layers", "num_attention_heads", "head_dim", "sliding_window", "layer_types"],
  other: ["num_hidden_layers", "num_key_value_heads", "head_dim", "sliding_window", "layer_types",
    "global_head_dim", "num_global_key_value_heads", "attention_k_eq_v", "num_kv_shared_layers"],
};

export const relErrInput = (d: UiData): Input =>
  ({ name: "relErr", value: fmtErr(d.relErr.value), note: `${d.relErr.label} (${d.relErr.source})` });
const pct = (x: number) => `±${+(x * 100).toFixed(2)}%`;
const fmtErr = (r: EngineRelErr) => typeof r === "number" ? pct(r) : t(`trọng số ${pct(r.weights)}, KV ${pct(r.kv)}, hồi quy ${pct(r.recurrent)}`, `weights ${pct(r.weights)}, KV ${pct(r.kv)}, recurrent ${pct(r.recurrent)}`);

// Formula + inputs of the three model-memory parts; shared by every view that has no hardware in it too.
export function memoryDetails(d: UiData, c: Omit<Config, "hw">, hasRecurrent: boolean): Record<"weights" | "kv" | "recurrent", Detail> {
  const m = d.models.find((x) => x.id === c.model)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  const errInput = relErrInput(d);
  const kvFields = KV_FIELDS[m.attention] ?? KV_FIELDS.other;
  const rk = recurrentLayers(m);
  const mamba = rk === "mamba";
  return {
    weights: {
      title: t("Trọng số", "Weights"),
      formula: m.fields.params_language
        ? t("weightsBytes = params_language × bpw / 8 (GGUF chỉ chứa phần ngôn ngữ: không vision tower, không đầu MTP)", "weightsBytes = params_language × bpw / 8 (GGUF holds only the language part: no vision tower, no MTP head)")
        : "weightsBytes = params_total × bpw / 8",
      inputs: [field(m, "params_language") ?? field(m, "params_total"), { name: t(`bpw (${q.id}, đo trên ${q.measured_on})`, `bpw (${q.id}, measured on ${q.measured_on})`), value: `${q.entry.value} ${q.entry.unit ?? ""}`,
        status: q.entry.status, sources: q.entry.sources, note: q.entry.note }, errInput].filter((x): x is Input => !!x),
      note: m.fields.num_experts ? t("MoE: mọi expert đều nằm trong bộ nhớ, nên dùng params_total.", "MoE: every expert sits in memory, so params_total is used.") : undefined,
    },
    kv: {
      title: "KV cache",
      formula: m.attention === "mla"
        ? "kvCacheBytes = Σ_layer (kv_lora_rank + qk_rope_head_dim) × bytes(kv_dtype) × tokens × sequences"
          + (m.fields.kv_source_layers ? t("; layer đọc KV của layer khác: 0", "; layers that read another layer's KV: 0") : "")
          + (m.fields.indexer_types ? t("; chỉ layer indexer full cộng thêm key của indexer", "; only full indexer layers add the indexer's keys") : "")
        : t("kvCacheBytes = Σ_layer 2 × n_kv_heads × head_dim × bytes(kv_dtype) × tokens_layer × sequences; tokens_layer = min(context, sliding_window) với layer sliding; llama.cpp cấp cho cả nhóm sliding pad256(min(context × sequences, sliding_window × sequences + n_ubatch)) ô (n_ubatch = ô -ub, mặc định 512)", "kvCacheBytes = Σ_layer 2 × n_kv_heads × head_dim × bytes(kv_dtype) × tokens_layer × sequences; tokens_layer = min(context, sliding_window) for sliding layers; llama.cpp gives the whole sliding group pad256(min(context × sequences, sliding_window × sequences + n_ubatch)) cells (n_ubatch = the -ub field, default 512)")
          + (m.fields.global_head_dim ? t("; layer full dùng head_dim = global_head_dim, n_kv_heads = num_global_key_value_heads khi attention_k_eq_v", "; full layers use head_dim = global_head_dim, n_kv_heads = num_global_key_value_heads when attention_k_eq_v") : "")
          + (m.fields.num_kv_shared_layers?.value ? t("; num_kv_shared_layers layer cuối dùng lại KV của layer trước: 0", "; the last num_kv_shared_layers layers reuse an earlier layer's KV: 0") : ""),
      inputs: [
        ...kvFields.map((k) => field(m, k)).filter((x): x is Input => !!x),
        { name: "kv_dtype", value: c.kv, note: t("byte/phần tử theo engine KV_BYTES (định dạng khối llama.cpp)", "bytes per element from the engine's KV_BYTES (llama.cpp block formats)") },
        { name: "context_tokens", value: String(c.ctx) },
        { name: "sequences", value: String(c.seq) },
        errInput,
      ],
    },
    recurrent: {
      title: mamba ? t("Trạng thái hồi quy (Mamba2)", "Recurrent state (Mamba2)") : t("Trạng thái hồi quy (Gated DeltaNet)", "Recurrent state (Gated DeltaNet)"),
      formula: mamba
        ? t("recurrentStateBytes = n_layer_mamba × 4 × [(conv_kernel − 1) × (d_inner + 2 × n_groups × ssm_state_size) + ssm_state_size × d_inner] × sequences; d_inner = mamba_num_heads × mamba_head_dim (f32, không phụ thuộc context)", "recurrentStateBytes = n_layer_mamba × 4 × [(conv_kernel − 1) × (d_inner + 2 × n_groups × ssm_state_size) + ssm_state_size × d_inner] × sequences; d_inner = mamba_num_heads × mamba_head_dim (f32, independent of context)")
        : t("recurrentStateBytes = n_layer_linear × 4 × [(K − 1) × (Hv × Dv + 2 × Hk × Dk) + Dk × Hv × Dv] × sequences (f32, không phụ thuộc context)", "recurrentStateBytes = n_layer_linear × 4 × [(K − 1) × (Hv × Dv + 2 × Hk × Dk) + Dk × Hv × Dv] × sequences (f32, independent of context)"),
      inputs: [
        ...["layer_types", ...(mamba ? MAMBA_FIELDS : ["linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads", "linear_value_head_dim"])]
          .map((k) => field(m, k)).filter((x): x is Input => !!x),
        { name: "sequences", value: String(c.seq) },
        errInput,
      ],
      note: !rk ? t("Model không có layer linear_attention hay mamba: không có trạng thái hồi quy.", "The model has no linear_attention or mamba layers: no recurrent state.")
        : hasRecurrent ? t("Mỗi sequence một bản trạng thái; llama.cpp nhân thêm khi bật speculative decoding có rollback (n_rs_seq > 0), chưa tính ở đây.", "One copy of the state per sequence; llama.cpp adds more with speculative decoding that rolls back (n_rs_seq > 0), not counted here.")
        : mamba ? t("Hồ sơ model chưa có kích thước Mamba2 (mamba_*, ssm_state_size, conv_kernel, n_groups): phần này CHƯA có trong thanh.", "The model profile has no Mamba2 sizes yet (mamba_*, ssm_state_size, conv_kernel, n_groups): this part is NOT in the bar.")
        : t("Hồ sơ model chưa có kích thước Gated DeltaNet (linear_*): phần này CHƯA có trong thanh.", "The model profile has no Gated DeltaNet sizes yet (linear_*): this part is NOT in the bar."),
    },
  };
}

export const OVERHEAD = (): Detail => ({
  title: "Overhead / activation",
  formula: t("chưa mô hình hoá", "not modelled yet"),
  inputs: [],
  note: t("Engine chưa có công thức cho buffer tính toán (compute buffer) và activation của runtime. Phần này KHÔNG có trong thanh; dung lượng thực còn lại sẽ ít hơn. Log llama.cpp công khai cho Qwen3.5/3.6 ghi compute buffer trên GPU từ khoảng 0,15 đến hơn 4 GiB tuỳ n_ubatch, context, backend và cách chia thiết bị.", "The engine has no formula yet for the runtime's compute buffer and activations. This part is NOT in the bar; the real free memory will be lower. Public llama.cpp logs for Qwen3.5/3.6 show a GPU compute buffer from about 0.15 to over 4 GiB depending on n_ubatch, context, backend and how the devices are split."),
});

export function buildView(d: UiData, c: Config, r: FitResult, unit: Unit): View {
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  const errInput = relErrInput(d);

  const kvEnd = r.weights.typical + r.kv.typical;
  const segments: Segment[] = [
    { part: "weights", label: t("Trọng số", "Weights"), from: 0, to: r.weights.typical, text: fmtRange(r.weights, unit) },
    { part: "kv", label: "KV cache", from: r.weights.typical, to: kvEnd, text: fmtRange(r.kv, unit) },
  ];
  if (r.recurrent && r.recurrent.typical > 0) {
    segments.push({ part: "recurrent", label: t("Trạng thái hồi quy", "Recurrent state"), from: kvEnd, to: r.used.typical, text: fmtRange(r.recurrent, unit) });
  }
  if (r.free.typical > 0) {
    segments.push({ part: "free", label: t("Còn trống", "Free"), from: r.used.typical, to: r.capacityBytes, text: fmtRange(r.free, unit) });
  }
  const details = memoryDetails(d, c, r.recurrent != null);
  if (r.gpuWeightsExact) {
    // The bar holds what llama.cpp puts on the GPU (all layers offloaded); the rest of the weights stay in system RAM.
    const w = details.weights;
    details.weights = {
      ...w,
      title: t("Trọng số trên GPU", "Weights on the GPU"),
      formula: t("weightsBytes (GPU) = (Σ params_per_layer + params_output + params_embedding nếu tied) × bpw / 8; params_embedding và params_embedding_per_layer ở RAM hệ thống", "weightsBytes (GPU) = (Σ params_per_layer + params_output + params_embedding if tied) × bpw / 8; params_embedding and params_embedding_per_layer in system RAM"),
      inputs: [...["params_per_layer", "params_embedding", "params_embedding_per_layer", "params_output", "tie_word_embeddings"].map((k) => field(m, k)),
        ...w.inputs.filter((x) => !/^params_(total|language)$/.test(x.name))].filter((x): x is Input => !!x),
      note: [t(`llama.cpp luôn giữ lớp input (embedding${m.fields.params_embedding_per_layer ? ", bảng Per-Layer Embeddings" : ""}) ở CPU, kể cả khi mọi layer lên GPU; model tied nạp thêm một bản embedding lên GPU làm output. Phần ở RAM hệ thống: ${fmtRange(r.cpuWeights!, unit)}, không tính vào thanh.`,
      `llama.cpp always keeps the input layer (embedding${m.fields.params_embedding_per_layer ? ", the Per-Layer Embeddings table" : ""}) on the CPU, even with every layer on the GPU; a tied model loads one more copy of the embedding onto the GPU as its output. The part in system RAM: ${fmtRange(r.cpuWeights!, unit)}, not counted in the bar.`), w.note].filter(Boolean).join(" "),
    };
  }
  const n = gpuCount(d, c);
  const capInputs = [field(h, "memory_gb"), field(h, "gpu_memory_fraction_default"),
    n > 1 ? { name: "ngpu", value: String(n), note: t("GPU cùng loại, chọn trên thanh cấu hình", "identical GPUs, picked in the setup bar") } : null].filter((x): x is Input => !!x);
  const all = [m.status, h.status, q.entry.status, ...Object.values(m.fields).map((f) => f.status),
    ...capInputs.map((i) => i.status)];

  return {
    title: TITLE(),
    verdict: r.verdict,
    verdictText: VERDICT_TEXT()[r.verdict],
    scaleMax: Math.max(r.capacityBytes, r.used.high),
    capacity: r.capacityBytes,
    band: r.used,
    segments,
    unverified: all.includes("provisional"),
    details: {
      ...details,
      overhead: OVERHEAD(),
      free: {
        title: t("Còn trống", "Free"),
        formula: n > 1
          ? t("capacity = ngpu × memory_gb × 1e9; trống = capacity − (trọng số + KV + trạng thái hồi quy)", "capacity = ngpu × memory_gb × 1e9; free = capacity − (weights + KV + recurrent state)")
          : t("capacity = memory_gb × 1e9 × gpu_memory_fraction_default (nếu có); trống = capacity − (trọng số + KV + trạng thái hồi quy)", "capacity = memory_gb × 1e9 × gpu_memory_fraction_default (if any); free = capacity − (weights + KV + recurrent state)"),
        inputs: [...capInputs, errInput],
        note: n > 1 ? t("llama.cpp chia layer cho các GPU theo tỉ lệ bộ nhớ (-ts mặc định) và dừng nạp khi một GPU đầy, nên ngoài tổng, từng GPU cũng phải vừa: kết luận là của GPU sát nhất.", "llama.cpp splits the layers across the GPUs in proportion to their memory (default -ts) and stops loading when one GPU is full, so besides the total, each GPU must fit too: the verdict is the tightest GPU's.") : undefined,
      },
    },
  };
}
