// "So với máy thật": read the startup log of llama.cpp or vLLM the user pasted and set each measured buffer next to the estimate.
// Only lines whose format is pinned in SOURCES are read; everything else in the paste is ignored. No DOM, no engine calls.
import type { Range } from "../../engine/src/memory.ts";
import type { FitResult } from "../../engine/src/fit.ts";
import type { Source } from "./fitbar.ts";
import { t } from "./i18n.ts";

const LLAMA = "https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0";
const VLLM = "https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d";
export const SOURCES: Record<"llama" | "vllm", Source[]> = {
  llama: [
    { url: `${LLAMA}/src/llama-model.cpp#L2131-L2136`, title: "llama.cpp: \"<dev> model buffer size = … MiB\"", retrieved_at: "2026-12-16" },
    { url: `${LLAMA}/src/llama-kv-cache.cpp#L276-L291`, title: "llama.cpp: \"<dev> KV buffer size\", \"llama_kv_cache: size = … (cells, layers, seqs), K (type), V (type)\"", retrieved_at: "2026-12-16" },
    { url: `${LLAMA}/src/llama-context.cpp#L395-L420`, title: "llama.cpp: n_ctx padded to 256, n_seq_max, n_ctx_seq, n_ubatch", retrieved_at: "2026-12-16" },
    { url: `${LLAMA}/src/llama-context.cpp#L900-L911`, title: "llama.cpp: \"<dev> compute buffer size = … MiB\"", retrieved_at: "2026-12-16" },
  ],
  vllm: [
    { url: `${VLLM}/vllm/v1/worker/gpu/model_runner.py#L480-L484`, title: "vLLM: \"Model loading took … GiB memory\"", retrieved_at: "2026-12-16" },
    { url: `${VLLM}/vllm/v1/worker/gpu_worker.py#L905-L908`, title: "vLLM: \"Available KV cache memory: … GiB\"", retrieved_at: "2026-12-16" },
    { url: `${VLLM}/vllm/v1/core/kv_cache_utils.py#L1192-L1207`, title: "vLLM: \"GPU KV cache size: … tokens, Maximum concurrency for … tokens per request: …x\"", retrieved_at: "2026-12-16" },
  ],
};

const MiB = 1024 ** 2, GiB = 1024 ** 3;
export type Buffers = Record<string, number>; // device name → bytes
export interface KvLine { bytes: number; cells: number; layers: number; seqs: number; k: string; v: string }
export interface LlamaLog {
  runtime: "llama.cpp";
  model: Buffers; kv: Buffers; rs: Buffers; compute: Buffers; output: Buffers;
  kvLines: KvLine[];
  nCtx: number | null; nCtxSeq: number | null; nSeq: number | null; nUbatch: number | null; kvUnified: boolean | null;
  offloaded: [number, number] | null; fileType: string | null; fileBpw: number | null;
  shape: { name: string | null; arch: string | null; layers: number | null; embd: number | null; heads: number | null; kvHeads: number | null; headDim: number | null; params: number | null };
}
export interface VllmLog { runtime: "vllm"; weights: number | null; kvAvail: number | null; kvTokens: number | null; maxLen: number | null; concurrency: number | null }
export type RunLog = LlamaLog | VllmLog;

const num = (s: string) => Number(s.replace(/,/g, ""));
// Buffers that live in system RAM: CPU, CPU_Mapped, CPU_REPACK, CUDA_Host, … Everything else is a GPU (CUDA0, ROCm0, Vulkan0, MTL0, SYCL0…).
export const isHost = (dev: string) => /cpu|host/i.test(dev);
export const sum = (b: Buffers, host?: boolean) => Object.entries(b).filter(([k]) => host == null || isHost(k) === host).reduce((s, [, v]) => s + v, 0);

// null when the paste has none of the lines we read.
export function parseLog(text: string): RunLog | null {
  const lines = text.split(/\r?\n/);
  const L: LlamaLog = { runtime: "llama.cpp", model: {}, kv: {}, rs: {}, compute: {}, output: {}, kvLines: [], nCtx: null, nCtxSeq: null, nSeq: null, nUbatch: null, kvUnified: null, offloaded: null, fileType: null, fileBpw: null,
    shape: { name: null, arch: null, layers: null, embd: null, heads: null, kvHeads: null, headDim: null, params: null } };
  const V: VllmLog = { runtime: "vllm", weights: null, kvAvail: null, kvTokens: null, maxLen: null, concurrency: null };
  let llama = 0, vllm = 0;
  const buf: [RegExp, Buffers][] = [[/(\S+)\s+model buffer size\s*=\s*([\d.]+)\s*MiB/, L.model], [/(\S+)\s+KV buffer size\s*=\s*([\d.]+)\s*MiB/, L.kv],
    [/(\S+)\s+RS buffer size\s*=\s*([\d.]+)\s*MiB/, L.rs], [/(\S+)\s+compute buffer size\s*=\s*([\d.]+)\s*MiB/, L.compute], [/(\S+)\s+output buffer size\s*=\s*([\d.]+)\s*MiB/, L.output]];
  for (const s of lines) {
    let m: RegExpMatchArray | null;
    let hit = false;
    for (const [re, into] of buf) if ((m = s.match(re))) { into[m[1]] = (into[m[1]] ?? 0) + Number(m[2]) * MiB; hit = true; break; }
    if (hit) { llama++; continue; }
    if ((m = s.match(/size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(\d+)\s*cells,\s*(\d+)\s*layers,\s*(\d+)\/\d+\s*seqs\),\s*K\s*\((\w+)\):[^,]*,\s*V\s*\((\w+)\)/))) {
      L.kvLines.push({ bytes: Number(m[1]) * MiB, cells: +m[2], layers: +m[3], seqs: +m[4], k: m[5], v: m[6] }); llama++; continue;
    }
    if ((m = s.match(/\bn_ctx_seq\s*=\s*(\d+)/))) { L.nCtxSeq = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_ctx\s*=\s*(\d+)/))) { L.nCtx = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_seq_max\s*=\s*(\d+)/))) { L.nSeq = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_ubatch\s*=\s*(\d+)/))) { L.nUbatch = +m[1]; llama++; continue; }
    if ((m = s.match(/\bkv_unified\s*=\s*(true|false)/))) { L.kvUnified = m[1] === "true"; llama++; continue; }
    if ((m = s.match(/offloaded (\d+)\/(\d+) layers to GPU/))) { L.offloaded = [+m[1], +m[2]]; llama++; continue; }
    // print_info (llama-model.cpp): the model the log loaded, to tell it apart from the one on screen.
    if ((m = s.match(/\bgeneral\.name\s*=\s*(.+?)\s*$/))) { L.shape.name = m[1]; llama++; continue; }
    if ((m = s.match(/\barch\s*=\s*(\S+)/))) { L.shape.arch = m[1]; llama++; continue; }
    if ((m = s.match(/\bn_layer\s*=\s*(\d+)/))) { L.shape.layers = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_embd\s*=\s*(\d+)/))) { L.shape.embd = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_head\s*=\s*(\d+)\s*$/))) { L.shape.heads = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_head_kv\s*=\s*(\d+)\s*$/))) { L.shape.kvHeads = +m[1]; llama++; continue; }
    if ((m = s.match(/\bn_embd_head_k\s*=\s*(\d+)/))) { L.shape.headDim = +m[1]; llama++; continue; }
    if ((m = s.match(/\bmodel params\s*=\s*([\d.]+)\s*([TBMK])/))) { L.shape.params = Math.round(Number(m[1]) * { T: 1e12, B: 1e9, M: 1e6, K: 1e3 }[m[2] as "T"]); llama++; continue; }
    if ((m = s.match(/file type\s*=\s*(.+?)\s*$/))) { L.fileType = m[1]; llama++; continue; }
    if ((m = s.match(/file size\s*=\s*[\d.]+\s*[MG]iB\s*\(([\d.]+)\s*BPW\)/))) { L.fileBpw = +m[1]; llama++; continue; }
    // vLLM: with tensor parallel every rank prints its own line; the first is kept (rank 0 usually comes first).
    if ((m = s.match(/Model loading took\s+([\d.]+)\s*GiB/))) { V.weights ??= Number(m[1]) * GiB; vllm++; continue; }
    if ((m = s.match(/Available KV cache memory:\s*([\d.]+)\s*GiB/))) { V.kvAvail ??= Number(m[1]) * GiB; vllm++; continue; }
    if ((m = s.match(/KV cache size:\s*([\d,]+)\s*tokens/))) {
      V.kvTokens ??= num(m[1]); vllm++;
      const c = s.match(/Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x/);
      if (c) { V.maxLen ??= num(c[1]); V.concurrency ??= Number(c[2]); }
      continue;
    }
  }
  if (!llama && !vllm) return null;
  return vllm > llama ? V : L;
}

// "Q4_K - Medium" → Q4_K_M (llama_ftype_name); other names are the quant id itself.
export function ftypeQuant(name: string | null): string | null {
  if (!name) return null;
  const m = name.match(/^(\w+?)\s*-\s*(Small|Medium|Large)\b/i);
  if (m) return `${m[1].toUpperCase()}_${m[2][0].toUpperCase()}`;
  const w = name.match(/^([\w]+)/);
  return w ? w[1].toUpperCase() : null;
}

// llama.cpp's cache type names → the engine's KvDtype (f8_e4m3 is fp8).
const KV_OF: Record<string, string> = { f32: "f32", f16: "f16", bf16: "bf16", f8_e4m3: "fp8", q8_0: "q8_0", q5_1: "q5_1", q5_0: "q5_0", q4_1: "q4_1", q4_0: "q4_0", iq4_nl: "iq4_nl" };

export interface LogConfig { ctx: number; seq: number; kv: string; ub: number; nku: boolean; quant?: string }
// The settings the log ran with, in the app's terms: what to apply so that the estimate describes the same run.
export function logConfig(l: LlamaLog, quants: string[]): Partial<LogConfig> {
  const o: Partial<LogConfig> = {};
  if (l.nSeq) o.seq = l.nSeq;
  if (l.nCtxSeq) o.ctx = l.nCtxSeq; else if (l.nCtx) o.ctx = Math.floor(l.nCtx / (l.nSeq ?? 1));
  const k = l.kvLines[0]?.k;
  if (k && KV_OF[k] && l.kvLines.every((x) => x.k === k && x.v === k)) o.kv = KV_OF[k];
  if (l.nUbatch) o.ub = l.nUbatch;
  if (l.kvUnified != null && (l.nSeq ?? 1) > 1) o.nku = !l.kvUnified;
  const q = ftypeQuant(l.fileType);
  if (q && quants.includes(q)) o.quant = q;
  return o;
}

// Fields of the log that disagree with the config on screen; the comparison only means something once these are empty.
export function mismatches(l: LlamaLog, c: LogConfig, quants: string[]): string[] {
  const want = logConfig(l, quants), out: string[] = [];
  // llama.cpp pads n_ctx to a multiple of 256, so a few tokens more is the same run.
  if (want.ctx != null && (want.ctx < c.ctx || want.ctx - c.ctx >= 256)) out.push(t(`context ${want.ctx.toLocaleString("vi")} token (đang chọn ${c.ctx.toLocaleString("vi")})`, `context ${want.ctx.toLocaleString("en")} tokens (selected ${c.ctx.toLocaleString("en")})`));
  if (want.seq != null && want.seq !== c.seq) out.push(t(`${want.seq} sequence (đang chọn ${c.seq})`, `${want.seq} sequences (selected ${c.seq})`));
  if (want.kv != null && want.kv !== c.kv) out.push(t(`KV ${want.kv} (đang chọn ${c.kv})`, `KV ${want.kv} (selected ${c.kv})`));
  if (want.quant != null && c.quant != null && want.quant !== c.quant) out.push(t(`quant ${want.quant} (đang chọn ${c.quant})`, `quant ${want.quant} (selected ${c.quant})`));
  if (want.nku != null && want.nku !== c.nku) out.push(want.nku ? "--no-kv-unified" : t("KV unified", "unified KV"));
  return out;
}

// Does the model on screen have the shape of the one in the log? null when the log does not say.
interface Shaped { id: string; status?: string; fields: Record<string, { value?: unknown } | undefined> }
const field = (m: Shaped, k: string) => m.fields[k]?.value as number | undefined;
export function sameShape(l: LlamaLog, m: Shaped): boolean | null {
  const s = l.shape;
  if (s.layers == null && s.embd == null) return null;
  return (s.layers == null || field(m, "num_hidden_layers") === s.layers) && (s.embd == null || field(m, "hidden_size") === s.embd)
    && (s.heads == null || field(m, "num_attention_heads") === s.heads)
    // KV shape, where both sides have it (a profile without head_dim is not ruled out by it).
    && (s.kvHeads == null || field(m, "num_key_value_heads") == null || field(m, "num_key_value_heads") === s.kvHeads)
    && (s.headDim == null || field(m, "head_dim") == null || field(m, "head_dim") === s.headDim);
}
// The profiles that could be the logged model: same layers, width and heads, closest parameter count first.
// sameName: the profile is the logged model by name, not only a model of the same shape (a fine-tune, another packaging).
export function sameName(l: LlamaLog, id: string): boolean {
  const key = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
  return !!l.shape.name && key(id.split("/").pop()!).startsWith(key(l.shape.name));
}
export function shapeMatches<M extends Shaped>(l: LlamaLog, models: M[]): M[] {
  if (l.shape.layers == null || l.shape.embd == null) return [];
  const p = l.shape.params;
  const gap = (m: M) => (p == null ? 0 : Math.abs((field(m, "params_total") ?? Infinity) - p) / p);
  // general.name "Qwen3 8B" → "qwen38b": a repo whose name is exactly that comes first, then one that contains it (fine-tunes of the same base share the shape).
  const key = (x: string) => x.toLowerCase().replace(/[^a-z0-9]/g, "");
  const want = l.shape.name ? key(l.shape.name) : "";
  const name = (m: M) => { const n = key(m.id.split("/").pop()!); return !want ? 2 : n === want ? 0 : n.startsWith(want) ? 1 : 2; };
  return models.filter((m) => sameShape(l, m)).filter((m) => p == null || gap(m) < 0.15)
    .sort((a, b) => name(a) - name(b) || gap(a) - gap(b) || Number(b.status === "verified") - Number(a.status === "verified") || a.id.length - b.id.length);
}

export type RowKey = "weights" | "cpuWeights" | "kv" | "recurrent" | "compute" | "output" | "total";
export interface Row {
  key: RowKey; label: string; measured: number; predicted: Range | null;
  err: number | null; // (measured − typical) / typical
  inRange: boolean | null;
  note: string;
}

const row = (key: RowKey, label: string, measured: number, predicted: Range | null, note: string): Row => ({
  key, label, measured, predicted, note,
  err: predicted && predicted.typical > 0 ? (measured - predicted.typical) / predicted.typical : null,
  inRange: predicted ? measured >= predicted.low && measured <= predicted.high : null,
});

// Measured llama.cpp buffers next to fitMemory's estimate. Rows only for what the log has.
export function compareLlama(l: LlamaLog, r: FitResult): Row[] {
  const rows: Row[] = [];
  const partial = l.offloaded != null && l.offloaded[0] < l.offloaded[1];
  const gw = sum(l.model, false), hw = sum(l.model, true);
  if (gw > 0) rows.push(row("weights", t("Trọng số trên GPU", "Weights on the GPU"), gw, partial ? null : r.weights,
    partial ? t(`Chỉ ${l.offloaded![0]}/${l.offloaded![1]} layer lên GPU, còn FitLens tính khi mọi layer ở GPU`, `Only ${l.offloaded![0]}/${l.offloaded![1]} layers on the GPU; FitLens assumes every layer is`) : t("Tổng các dòng \"model buffer size\" của GPU", "Sum of the GPU \"model buffer size\" lines")));
  if (hw > 0) rows.push(row("cpuWeights", t("Trọng số ở RAM", "Weights in RAM"), hw, partial ? null : r.cpuWeights,
    t("Embedding đầu vào và phần không offload; với mmap là vùng file được ánh xạ", "The input embedding and whatever is not offloaded; with mmap, the mapped part of the file")));
  const kv = sum(l.kv) || l.kvLines.reduce((s, x) => s + x.bytes, 0);
  if (kv > 0) rows.push(row("kv", "KV cache", kv, r.kv, l.kvLines.length
    ? l.kvLines.map((x) => t(`${x.cells.toLocaleString("vi")} ô × ${x.layers} layer, K ${x.k} / V ${x.v}`, `${x.cells.toLocaleString("en")} cells × ${x.layers} layers, K ${x.k} / V ${x.v}`)).join(" + ")
    : t("Tổng các dòng \"KV buffer size\"", "Sum of the \"KV buffer size\" lines")));
  const rs = sum(l.rs);
  if (rs > 0) rows.push(row("recurrent", t("Trạng thái hồi quy", "Recurrent state"), rs, r.recurrent, t("Tổng các dòng \"RS buffer size\"", "Sum of the \"RS buffer size\" lines")));
  const cg = sum(l.compute, false);
  if (cg > 0) rows.push(row("compute", t("Buffer tính toán (GPU)", "Compute buffer (GPU)"), cg, null,
    t("FitLens chưa ước lượng phần này: để dư thêm chừng này ngoài con số dự đoán", "FitLens does not estimate this yet: leave this much on top of the prediction")));
  const og = sum(l.output, false);
  if (og > 0) rows.push(row("output", t("Buffer đầu ra (GPU)", "Output buffer (GPU)"), og, null, t("Logit của batch cuối; nhỏ", "Logits of the last batch; small")));
  const gpuAll = gw + sum(l.kv, false) + sum(l.rs, false);
  if (gw > 0 && !partial) rows.push(row("total", t("Tổng đã dự đoán (GPU)", "Predicted total (GPU)"), gpuAll, r.used, t("Trọng số + KV + trạng thái trên GPU, chưa gồm buffer tính toán", "Weights + KV + state on the GPU, without the compute buffer")));
  return rows;
}

// One sentence for the top of the card.
export function verdict(rows: Row[]): { tone: "ok" | "warn" | "bad"; text: string } | null {
  // GPU parts only: the RAM part is small and depends on mmap; it stays in the table.
  const scored = rows.filter((x) => x.err != null && x.key !== "total" && x.key !== "cpuWeights");
  if (!scored.length) return null;
  const worst = scored.reduce((a, b) => (Math.abs(b.err!) > Math.abs(a.err!) ? b : a));
  const pct = Math.round(Math.abs(worst.err!) * 100);
  const lower = (x: string) => x[0].toLowerCase() + x.slice(1);
  if (scored.every((x) => x.inRange)) return { tone: "ok", text: t(`Khớp: mọi phần trên GPU nằm trong dải dự đoán (lệch lớn nhất ${pct}%, ở ${lower(worst.label)}).`, `Match: every part on the GPU is inside the predicted range (largest gap ${pct}%, ${lower(worst.label)}).`) };
  return { tone: pct > 25 ? "bad" : "warn", text: t(`${worst.label} lệch ${pct}% so với dự đoán.`, `${worst.label} is ${pct}% off the prediction.`) };
}

// Measured vLLM numbers next to the KV pool model (concurrency.ts). kvTokens is per KV cache group, so it is compared only
// for models with one group (full attention everywhere).
export interface VllmEstimate { weights: Range; kvPool: Range; totalBlocks: Range; blockSize: number; groups: number }
export function compareVllm(v: VllmLog, e: VllmEstimate): Row[] {
  const rows: Row[] = [];
  const scale = (x: Range, k: number): Range => ({ low: x.low * k, typical: x.typical * k, high: x.high * k });
  if (v.weights != null) rows.push(row("weights", t("Trọng số", "Weights"), v.weights, e.weights, t("\"Model loading took … GiB\": bộ nhớ GPU tăng thêm khi nạp model", "\"Model loading took … GiB\": GPU memory added by loading the model")));
  if (v.kvAvail != null) rows.push(row("kv", t("Pool KV", "KV pool"), v.kvAvail, e.kvPool, t("\"Available KV cache memory\": phần còn lại sau trọng số, activation lúc profile và CUDA graph", "\"Available KV cache memory\": what is left after weights, profiling activations and CUDA graphs")));
  if (v.kvTokens != null && e.groups === 1) rows.push({ ...row("total", t("Số token trong pool", "Tokens in the pool"), v.kvTokens, scale(e.totalBlocks, e.blockSize), t("\"KV cache size: … tokens\" = số block × block_size", "\"KV cache size: … tokens\" = blocks × block_size")) });
  return rows;
}
