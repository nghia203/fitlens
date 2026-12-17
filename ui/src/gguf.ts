// A GGUF file on the user's machine, read in the browser (only its header: nothing is uploaded). Pure: bytes in, a model record out.
// Format: ggml/include/gguf.h + ggml/src/gguf.cpp; tensor sizes: the block size and bytes per block of each ggml type
// (ggml/src/ggml.c type_traits, struct sizes from ggml/src/ggml-common.h), all at llama.cpp 1579b02.
// The weights come from the file's own tensor types, byte for byte. The KV cache needs the attention shape: for plain full-attention
// architectures it is read from the header the way llama.cpp reads it; for the rest the matching profile in data/models gives it.
import type { ModelRec, QuantRec, Source, Sourced } from "./fitbar.ts";
import { t } from "./i18n.ts";

const LLAMA = "https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0";
export const TYPE_SOURCE: Source = { url: `${LLAMA}/ggml/src/ggml-common.h`, title: "ggml-common.h (block_* structs) + ggml.c type_traits", retrieved_at: "2026-12-16" };
export const HPARAM_SOURCE: Source = { url: `${LLAMA}/src/llama-model.cpp#L1698-L1751`, title: "llama-model.cpp load_hparams: n_head_kv defaults to n_head, n_embd_head_k = n_embd / n_head unless key_length is set", retrieved_at: "2026-12-16" };

// ggml type id → [name, elements per block, bytes per block] (sizeof the block struct, compiled from ggml-common.h).
export const GGML_TYPES: Record<number, [string, number, number]> = {
  0: ["F32", 1, 4], 1: ["F16", 1, 2], 2: ["Q4_0", 32, 18], 3: ["Q4_1", 32, 20], 6: ["Q5_0", 32, 22], 7: ["Q5_1", 32, 24], 8: ["Q8_0", 32, 34],
  9: ["Q8_1", 32, 36], 10: ["Q2_K", 256, 84], 11: ["Q3_K", 256, 110], 12: ["Q4_K", 256, 144], 13: ["Q5_K", 256, 176], 14: ["Q6_K", 256, 210],
  15: ["Q8_K", 256, 292], 16: ["IQ2_XXS", 256, 66], 17: ["IQ2_XS", 256, 74], 18: ["IQ3_XXS", 256, 98], 19: ["IQ1_S", 256, 50], 20: ["IQ4_NL", 32, 18],
  21: ["IQ3_S", 256, 110], 22: ["IQ2_S", 256, 82], 23: ["IQ4_XS", 256, 136], 24: ["I8", 1, 1], 25: ["I16", 1, 2], 26: ["I32", 1, 4], 27: ["I64", 1, 8],
  28: ["F64", 1, 8], 29: ["IQ1_M", 256, 56], 30: ["BF16", 1, 2], 34: ["TQ1_0", 256, 54], 35: ["TQ2_0", 256, 66], 39: ["MXFP4", 32, 17],
  40: ["NVFP4", 64, 36], 41: ["Q1_0", 128, 18], 42: ["Q2_0", 64, 18], 43: ["F8_E4M3", 1, 1],
};

export type GgufValue = number | bigint | boolean | string | GgufValue[];
export interface GgufTensor { name: string; ne: number[]; type: number }
export interface Gguf { version: number; meta: Record<string, GgufValue>; tensors: GgufTensor[] }

// The buffer ended inside the header: read at least `need` bytes from the start of the file and parse again.
export class NeedMore extends Error { need: number; constructor(need: number) { super(`need ${need} bytes`); this.need = need; } }
export class GgufError extends Error {}

export function parseGguf(buf: ArrayBuffer | Uint8Array): Gguf {
  const u8 = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let p = 0;
  const need = (n: number) => { if (p + n > u8.byteLength) throw new NeedMore(Math.max(u8.byteLength * 2, p + n)); };
  const u32 = () => { need(4); const v = dv.getUint32(p, true); p += 4; return v; };
  const i32 = () => { need(4); const v = dv.getInt32(p, true); p += 4; return v; };
  const u64 = () => { need(8); const v = dv.getBigUint64(p, true); p += 8; return v; };
  const n64 = () => { const v = u64(); if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new GgufError("count too large"); return Number(v); };
  const dec = new TextDecoder();
  const str = () => { const n = n64(); need(n); const s = dec.decode(u8.subarray(p, p + n)); p += n; return s; };
  const scalar = (type: number): GgufValue => {
    switch (type) {
      case 0: need(1); return dv.getUint8(p++);
      case 1: need(1); return dv.getInt8(p++);
      case 2: { need(2); const v = dv.getUint16(p, true); p += 2; return v; }
      case 3: { need(2); const v = dv.getInt16(p, true); p += 2; return v; }
      case 4: return u32();
      case 5: return i32();
      case 6: { need(4); const v = dv.getFloat32(p, true); p += 4; return v; }
      case 7: need(1); return dv.getUint8(p++) !== 0;
      case 8: return str();
      case 10: { const v = u64(); return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v; }
      case 11: { need(8); const v = dv.getBigInt64(p, true); p += 8; return Math.abs(Number(v)) <= Number.MAX_SAFE_INTEGER ? Number(v) : v; }
      case 12: { need(8); const v = dv.getFloat64(p, true); p += 8; return v; }
      default: throw new GgufError(`unknown GGUF value type ${type}`);
    }
  };
  need(4);
  if (dec.decode(u8.subarray(0, 4)) !== "GGUF") throw new GgufError(t("không phải file GGUF (thiếu chữ ký “GGUF” ở đầu file)", "not a GGUF file (no “GGUF” magic at the start)"));
  p = 4;
  const version = u32();
  if (version < 2 || version > 3) throw new GgufError(t(`GGUF phiên bản ${version} chưa được hỗ trợ (chỉ 2 và 3)`, `GGUF version ${version} is not supported (only 2 and 3)`));
  const nTensors = n64(), nKv = n64();
  const meta: Record<string, GgufValue> = {};
  for (let i = 0; i < nKv; i++) {
    const key = str(), type = i32();
    if (type === 9) {
      const et = i32(), n = n64();
      if (et === 8 || n <= 4096) { const arr: GgufValue[] = []; for (let k = 0; k < n; k++) arr.push(scalar(et)); meta[key] = arr; }
      else { // a large numeric array (token scores, types): skip it, nobody here reads it
        const size = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 }[et];
        if (size == null) throw new GgufError(`unknown GGUF array type ${et}`);
        need(n * size); p += n * size; meta[key] = [];
      }
    } else meta[key] = scalar(type);
  }
  const tensors: GgufTensor[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(), nd = u32();
    if (nd > 4) throw new GgufError(`tensor ${name}: ${nd} dimensions`);
    const ne: number[] = [];
    for (let k = 0; k < nd; k++) ne.push(n64());
    const type = i32();
    u64(); // offset in the data section
    tensors.push({ name, ne, type });
  }
  return { version, meta, tensors };
}

export function tensorElements(x: GgufTensor): number { return x.ne.reduce((a, b) => a * b, 1); }
// ggml_nbytes for a contiguous tensor: rows of ne[0] elements packed in blocks.
export function tensorBytes(x: GgufTensor): number {
  const ty = GGML_TYPES[x.type];
  if (!ty) throw new GgufError(t(`tensor ${x.name}: kiểu ggml ${x.type} chưa có trong bảng`, `tensor ${x.name}: ggml type ${x.type} is not in the table`));
  const [, blk, size] = ty;
  if (x.ne[0] % blk !== 0) throw new GgufError(`tensor ${x.name}: ne[0] = ${x.ne[0]} is not a multiple of ${blk}`);
  return (tensorElements(x) / blk) * size;
}

const num = (v: GgufValue | undefined): number | undefined => (typeof v === "number" ? v : typeof v === "bigint" ? Number(v) : undefined);
// A per-layer array (head_count_kv of hybrid models) counts only when every layer has the same value.
const uniform = (v: GgufValue | undefined): number | undefined | "mixed" => {
  if (!Array.isArray(v)) return num(v);
  const xs = v.map(num);
  return xs.length && xs.every((x) => x === xs[0]) ? xs[0] : "mixed";
};

// Architectures whose llama.cpp KV cache is plain full attention on every layer, when the header has no sliding window:
// K and V of n_head_kv × head_dim per token per layer, which is the engine's "gqa"/"mha" formula.
export const PLAIN_ARCHS = new Set(["llama", "qwen2", "qwen2moe", "qwen2vl", "qwen3", "qwen3moe", "qwen3vl", "qwen3vlmoe", "granite", "granitemoe",
  "phi3", "olmo2", "olmoe", "internlm2", "exaone", "starcoder2", "stablelm", "mistral3", "smollm3", "ernie4_5", "ernie4_5-moe", "seed_oss", "minicpm", "command-r"]);

export interface FileSummary {
  name: string; file: string; arch: string; files: number; bytes: number; params: number; bpw: number;
  types: [string, number][]; // ggml type → share of the weight bytes, largest first
}
export interface LocalModel { model: ModelRec; quant: QuantRec; summary: FileSummary; kvFrom: string | null; notes: string[] }
export const LOCAL_PREFIX = "local/";
export const LOCAL_QUANT = "GGUF";

// Weight bytes by llama.cpp placement group: blk.N → layer N, token_embd → input (CPU), output + output_norm → output layer,
// per_layer_token_embd (Gemma 3n/4 Per-Layer Embeddings) → input. Anything else (rope_freqs…) goes with the output.
function groups(tensors: GgufTensor[], nLayer: number) {
  const per = Array(nLayer).fill(0) as number[];
  let emb = 0, ple = 0, out = 0, mtp = 0, hasOutput = false, expert = 0;
  for (const x of tensors) {
    const b = tensorBytes(x);
    const m = /^blk\.(\d+)\./.exec(x.name);
    if (/_exps\./.test(x.name)) expert += b;
    if (m) { const il = Number(m[1]); if (il < nLayer) per[il] += b; else mtp += b; }
    else if (x.name === "token_embd.weight") emb += b;
    else if (x.name.startsWith("per_layer_token_embd")) ple += b;
    else { if (x.name === "output.weight") hasOutput = true; out += b; }
  }
  return { per, emb, ple, out, mtp, hasOutput, expert };
}

const field = (value: unknown, src: Source, note?: string, unit?: string): Sourced => ({ value, method: "file_metadata", status: "file", sources: [src], ...(note ? { note } : {}), ...(unit ? { unit } : {}) });

// KV fields copied from a profile: every attention field, none of the parameter counts (the file has its own).
const KV_KEYS = ["num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window", "layer_types", "global_head_dim",
  "num_global_key_value_heads", "attention_k_eq_v", "num_kv_shared_layers", "kv_lora_rank", "qk_rope_head_dim", "index_head_dim", "indexer_compress_ratio",
  "index_kpool", "indexer_types", "kv_source_layers", "compress_ratios", "kv_source_layer_ids", "num_nextn_predict_layers", "linear_conv_kernel_dim",
  "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads", "linear_value_head_dim", "mamba_num_heads", "mamba_head_dim", "ssm_state_size",
  "conv_kernel", "n_groups", "mamba_ssm_dtype", "hidden_size", "vocab_size"];

// Profiles whose shape is the file's: same hidden size, attention heads and layer count (the trunk, without NextN blocks).
export function matchProfiles(g: Gguf, profiles: ModelRec[]): ModelRec[] {
  const arch = String(g.meta["general.architecture"] ?? "");
  const k = (s: string) => g.meta[`${arch}.${s}`];
  const layers = num(k("block_count")), nextn = num(k("nextn_predict_layers")) ?? 0, hidden = num(k("embedding_length")), heads = uniform(k("attention.head_count"));
  return profiles.filter((m) => {
    const f = (x: string) => m.fields[x]?.value as number | undefined;
    return f("hidden_size") === hidden && (f("num_hidden_layers") === layers || f("num_hidden_layers") === (layers ?? 0) - nextn) && (heads === "mixed" || f("num_attention_heads") === heads);
  });
}

// From parsed files (one, or every shard of a split model) to a model record the engine and every view can use.
// prefer: the profile the user picked for the KV shape, among matchProfiles.
export function localModel(fileName: string, parts: Gguf[], profiles: ModelRec[], prefer?: string): LocalModel {
  const g = parts[0], arch = String(g.meta["general.architecture"] ?? "");
  if (!arch) throw new GgufError(t("header không có general.architecture", "the header has no general.architecture"));
  const tensors = parts.flatMap((x) => x.tensors);
  const splits = num(g.meta["split.count"]) ?? 1;
  if (parts.length < splits) throw new GgufError(t(`model chia làm ${splits} file; hãy chọn cả ${splits} file cùng lúc`, `the model is split into ${splits} files; pick all ${splits} at once`));
  const src: Source = { url: `gguf:${fileName}`, title: t(`Header GGUF của file trên máy (${fileName})`, `GGUF header of the local file (${fileName})`), retrieved_at: new Date().toISOString().slice(0, 10) };
  const k = (s: string) => g.meta[`${arch}.${s}`];
  const notes: string[] = [];

  const matches = matchProfiles(g, profiles);
  const base = (prefer && matches.find((m) => m.id === prefer)) || pickBest(String(g.meta["general.name"] ?? fileName), matches);
  const fields: Record<string, Sourced> = {};
  let attention: ModelRec["attention"];
  let kvFrom: string | null = null;
  const layersFile = num(k("block_count"));
  if (layersFile == null) throw new GgufError(t(`header không có ${arch}.block_count`, `the header has no ${arch}.block_count`));
  const plain = PLAIN_ARCHS.has(arch) && k("attention.sliding_window") == null && k("attention.kv_lora_rank") == null && k("ssm.state_size") == null;
  if (plain) {
    const heads = uniform(k("attention.head_count")), kvh = uniform(k("attention.head_count_kv") ?? k("attention.head_count")), hidden = num(k("embedding_length"));
    if (typeof heads !== "number" || typeof kvh !== "number" || !hidden) throw new GgufError(t("header thiếu số head attention", "the header lacks the attention head counts"));
    const kl = num(k("attention.key_length")), vl = num(k("attention.value_length"));
    const hd = kl ?? hidden / heads;
    if ((vl ?? hidden / heads) !== hd) throw new GgufError(t("K và V có head_dim khác nhau: engine chưa hỗ trợ", "K and V have different head sizes: not supported by the engine yet"));
    attention = kvh === heads ? "mha" : kvh === 1 ? "mqa" : "gqa";
    const how = kl == null ? t("không có key_length trong header: llama.cpp dùng embedding_length / head_count", "no key_length in the header: llama.cpp uses embedding_length / head_count") : undefined;
    Object.assign(fields, {
      num_hidden_layers: field(layersFile, src), num_attention_heads: field(heads, src), hidden_size: field(hidden, src),
      num_key_value_heads: k("attention.head_count_kv") == null ? field(kvh, HPARAM_SOURCE, t("không có head_count_kv trong header: llama.cpp dùng head_count", "no head_count_kv in the header: llama.cpp uses head_count")) : field(kvh, src),
      head_dim: field(hd, kl == null ? HPARAM_SOURCE : src, how),
    });
  } else if (base) {
    attention = base.attention;
    for (const key of KV_KEYS) if (base.fields[key]) fields[key] = base.fields[key];
    kvFrom = base.id;
    notes.push(t(`Kiến trúc ${arch} có KV cache đặc biệt: hình dạng attention lấy theo hồ sơ ${base.id} (cùng hidden_size, số head và số layer). Trọng số vẫn đọc từ file.`,
      `The ${arch} architecture has a special KV cache: the attention shape comes from the ${base.id} profile (same hidden size, heads and layers). The weights are still read from the file.`));
  } else {
    throw new GgufError(t(`Kiến trúc “${arch}” chưa đọc được KV cache từ header, và không có hồ sơ model nào cùng kích thước để mượn. Hãy chọn model tương ứng trong danh sách.`,
      `The “${arch}” architecture's KV cache cannot be read from the header yet, and no model profile has the same size to borrow it from. Pick the matching model from the list instead.`));
  }
  const nLayer = fields.num_hidden_layers.value as number;
  const gr = groups(tensors, nLayer);
  const bytes = gr.per.reduce((a, b) => a + b, 0) + gr.emb + gr.ple + gr.out + gr.mtp;
  const params = tensors.reduce((a, x) => a + tensorElements(x), 0);
  const bpw = (bytes * 8) / params;
  // The engine counts weights as params × bpw / 8: each group gets the parameter count that gives back its own bytes at the file's average bpw.
  const eq = (b: number) => Math.round((b * 8) / bpw);
  const per = gr.per.map(eq), emb = eq(gr.emb), ple = eq(gr.ple), out = eq(gr.out);
  const language = per.reduce((a, b) => a + b, 0) + emb + ple + out;
  const eqNote = t("Quy đổi từ số byte thật của file theo bpw trung bình của file, để mỗi nhóm có đúng số byte của nó.", "Converted from the file's real bytes at the file's average bpw, so each group has its exact bytes.");
  Object.assign(fields, {
    params_total: field(params, src, t("Tổng phần tử của mọi tensor trong file.", "Total elements of every tensor in the file.")),
    params_language: field(language, src, eqNote), params_per_layer: field(per, src, eqNote), params_embedding: field(emb, src, eqNote), params_output: field(out, src, eqNote),
    tie_word_embeddings: field(!gr.hasOutput, src, gr.hasOutput ? undefined : t("Không có tensor output.weight: llama.cpp dùng token_embd làm output.", "No output.weight tensor: llama.cpp uses token_embd as the output.")),
  });
  if (gr.ple) fields.params_embedding_per_layer = field(ple, src, eqNote);
  if (gr.mtp) { fields.params_mtp = field(eq(gr.mtp), src, eqNote); notes.push(t("File có khối MTP/NextN: mặc định không tính (llama.cpp chỉ nạp khi bật speculative decoding).", "The file has MTP/NextN blocks: not counted by default (llama.cpp loads them only with speculative decoding).")); }
  const ctx = num(k("context_length"));
  if (ctx) fields.max_context = field(ctx, src);
  else if (base?.fields.max_context) fields.max_context = base.fields.max_context;
  const nExp = num(k("expert_count")), used = num(k("expert_used_count"));
  if (nExp && nExp > 1) {
    fields.num_experts = field(nExp, src);
    if (used) {
      fields.num_experts_per_tok = field(used, src);
      fields.params_active = field(eq(bytes - gr.mtp - gr.expert + (gr.expert * used) / nExp), src, t("Phần không phải expert + tensor *_exps × expert_used_count / expert_count.", "Non-expert part + *_exps tensors × expert_used_count / expert_count."));
    }
  }
  const byType = new Map<string, number>();
  for (const x of tensors) { const n = GGML_TYPES[x.type][0]; byType.set(n, (byType.get(n) ?? 0) + tensorBytes(x)); }
  const name = String(g.meta["general.name"] ?? fileName.replace(/\.gguf$/i, ""));
  const id = `${LOCAL_PREFIX}${fileName.replace(/(-\d{5}-of-\d{5})?\.gguf$/i, "")}`;
  return {
    model: { id, status: "file", attention, fields },
    quant: { id: LOCAL_QUANT, format: "gguf", measured_on: fileName, entry: { value: bpw, unit: "bpw", method: "file_metadata", status: "file", sources: [src, TYPE_SOURCE],
      note: t("Bit trung bình mỗi trọng số của chính file này (tổng byte tensor × 8 / tổng phần tử).", "Average bits per weight of this very file (tensor bytes × 8 / elements).") } },
    summary: { name, file: fileName, arch, files: parts.length, bytes, params, bpw, types: [...byType.entries()].sort((a, b) => b[1] - a[1]).map(([n, b]) => [n, b / bytes]) },
    kvFrom, notes,
  };
}

// Among profiles of the same shape, the one whose name shares the most words with the file's general.name.
function pickBest(name: string, ms: ModelRec[]): ModelRec | undefined {
  const words = new Set(name.toLowerCase().split(/[^a-z0-9.]+/).filter(Boolean));
  const score = (m: ModelRec) => (m.id.split("/").pop() ?? "").toLowerCase().split(/[^a-z0-9.]+/).filter((w) => words.has(w)).length;
  return [...ms].sort((a, b) => score(b) - score(a) || Number(b.status === "verified") - Number(a.status === "verified"))[0];
}

// Reads just the header of each file (doubling the slice until it parses), in the order of the shards.
export async function readHeaders(files: { name: string; size: number; slice: (a: number, b: number) => { arrayBuffer: () => Promise<ArrayBuffer> } }[]): Promise<Gguf[]> {
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
  const out: Gguf[] = [];
  for (const f of sorted) {
    let n = Math.min(f.size, 8 << 20);
    for (;;) {
      try { out.push(parseGguf(await f.slice(0, n).arrayBuffer())); break; } catch (e) {
        if (!(e instanceof NeedMore) || n >= f.size) throw e instanceof NeedMore ? new GgufError(t("file bị cắt cụt: header dài hơn cả file", "the file is truncated: the header runs past its end")) : e;
        n = Math.min(f.size, Math.max(e.need, n * 2));
      }
    }
  }
  return out;
}

export const isLocal = (model: string) => model.startsWith(LOCAL_PREFIX);
// The quants a model can be shown with: the file's own "GGUF" only goes with the file's model (which also keeps the others, to see a re-quant).
export function quantsFor<Q extends { id: string }>(quants: Q[], model: string): Q[] {
  return isLocal(model) ? [...quants.filter((q) => q.id === LOCAL_QUANT), ...quants.filter((q) => q.id !== LOCAL_QUANT)] : quants.filter((q) => q.id !== LOCAL_QUANT);
}
