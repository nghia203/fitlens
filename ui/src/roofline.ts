// View 7 "Nhanh tới đâu, nghẽn ở đâu?": pure view-model on top of the engine's decode formulas.
// No speed formula here: the ceiling is decodeUpperBoundTps, the prediction decodeTps with a fit from data.json.
// buildRoofline runs in the worker; the text helpers run on the main thread.
import {
  activeParams, asRange, decodeTps, decodeUpperBoundTps, errFor, kvCacheBytes, LLAMA_DEFAULT_N_UBATCH, weightsBytes,
  type DecodeFit, type KvDtype, type ModelShape, type Range, type RelErr,
} from "../../engine/src/memory.ts";
import { field, fmtRange, rangeText, recurrentLayers, relErrInput, shapeOf, UNVERIFIED, type DecodeFitRec, type Detail, type Input, type UiData, type Unit } from "./fitbar.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Nhanh tới đâu, nghẽn ở đâu?", "How fast, and what holds it back?");
// The fits are measured with llama-bench defaults (f16 KV cache), so the view reads KV as f16.
export const KV_DTYPE: KvDtype = "f16";
export const NO_FIT = () => t("Chỉ là trần lý thuyết — chưa có số đo để ước tốc độ thực cho phần cứng/quant này", "Only the theoretical ceiling — no measurements yet to estimate real speed for this hardware/quant");

export interface RooflineConfig { model: string; hw: string; quant: string; ctx: number; ub?: number; swa?: boolean; nku?: boolean }
export interface RooflineInput {
  model: ModelShape; weightBpw: number; bandwidthGBs: number; contextTokens: number; xMax: number; nUbatch?: number; swaFull?: boolean; kvUnified?: boolean;
  relErr: RelErr; fit: DecodeFit | null; speedRelErr: number | null;
}
export type TimePart = "weights" | "kv" | "overhead";
export interface Point { ctx: number; upper: Range; predicted: Range | null }
export interface Roofline {
  weights: Range; kv: Range; // bytes read per token
  upper: Range; predicted: Range | null; // token/s
  split: Record<TimePart, Range>; // seconds per token; without a fit: plain read time (a = 1, b_s = 0)
  bottleneck: TimePart;
  points: Point[];
  xMax: number;
}

// Newest build group wins when several fits match (data.json sorts by first build).
export function findFit(d: UiData, c: RooflineConfig): DecodeFitRec | null {
  const h = d.hardware.find((x) => x.id === c.hw);
  return (d.decodeFits ?? []).filter((f) => f.vendor === h?.vendor && f.hardware_kind === h?.kind && f.quant === c.quant).at(-1) ?? null;
}

export function rooflineInput(d: UiData, c: RooflineConfig): RooflineInput {
  const m = d.models.find((x) => x.id === c.model);
  const h = d.hardware.find((x) => x.id === c.hw);
  const q = d.quants.find((x) => x.id === c.quant);
  if (!m || !h || !q) throw new Error(t("cấu hình không có trong dữ liệu", "this setup is not in the data"));
  const bw = h.fields.memory_bandwidth_gbs?.value as number | undefined;
  if (!bw) throw new Error(t("hồ sơ phần cứng chưa có memory_bandwidth_gbs", "the hardware profile has no memory_bandwidth_gbs yet"));
  const xMax = m.fields.max_context?.value as number | undefined;
  if (!xMax) throw new Error(t("hồ sơ model chưa có max_context", "the model profile has no max_context yet"));
  const f = findFit(d, c);
  return {
    model: shapeOf(m), weightBpw: q.entry.value as number, bandwidthGBs: bw, contextTokens: c.ctx, xMax, nUbatch: c.ub ?? LLAMA_DEFAULT_N_UBATCH, swaFull: c.swa, kvUnified: c.nku ? false : undefined,
    relErr: d.relErr.value, fit: f && { a: f.a, b_s: f.b_s }, speedRelErr: d.speedRelErr?.value ?? null,
  };
}

export function buildRoofline(i: RooflineInput, samples = 64): Roofline {
  const fit = i.fit ?? { a: 1, b_s: 0 };
  const w = asRange(weightsBytes(activeParams(i.model), i.weightBpw), errFor(i.relErr, "weights"));
  const kvAt = (ctx: number) => asRange(kvCacheBytes(i.model, ctx, 1, KV_DTYPE, KV_DTYPE, i.nUbatch ?? LLAMA_DEFAULT_N_UBATCH, i.swaFull, i.kvUnified), errFor(i.relErr, "kv"));
  // More bytes = lower ceiling: the ceiling's low end uses the high end of the byte ranges.
  const upperAt = (kv: Range): Range => ({
    low: decodeUpperBoundTps(w.high, kv.high, i.bandwidthGBs),
    typical: decodeUpperBoundTps(w.typical, kv.typical, i.bandwidthGBs),
    high: decodeUpperBoundTps(w.low, kv.low, i.bandwidthGBs),
  });
  const predAt = (kv: Range) => (i.fit && i.speedRelErr != null
    ? asRange(decodeTps(w.typical, kv.typical, i.bandwidthGBs, i.fit), i.speedRelErr) : null);
  // a × bytes / bandwidth: the bandwidth part of decodeTps's seconds/token, split by what is read.
  const secs = (b: Range): Range => ({ low: fit.a * b.low / (i.bandwidthGBs * 1e9), typical: fit.a * b.typical / (i.bandwidthGBs * 1e9), high: fit.a * b.high / (i.bandwidthGBs * 1e9) });
  const kv = kvAt(i.contextTokens);
  const split = { weights: secs(w), kv: secs(kv), overhead: { low: fit.b_s, typical: fit.b_s, high: fit.b_s } };
  const bottleneck = (Object.keys(split) as TimePart[]).reduce((a, b) => (split[b].typical > split[a].typical ? b : a));
  const xMax = Math.max(i.xMax, i.contextTokens);
  const points: Point[] = [];
  for (let k = 0; k <= samples; k++) {
    const ctx = Math.max(1, Math.round((xMax * k) / samples));
    const r = kvAt(ctx);
    points.push({ ctx, upper: upperAt(r), predicted: predAt(r) });
  }
  return { weights: w, kv, upper: upperAt(kv), predicted: predAt(kv), split, bottleneck, points, xMax };
}

export const fmtTps = (x: number) => `${x.toFixed(1)} token/s`;
export const fmtTpsRange = (r: Range) => rangeText(fmtTps(r.low), fmtTps(r.typical), fmtTps(r.high));
const ms = (s: number) => `${(s * 1000).toFixed(2)} ms`;
export const fmtMsRange = (r: Range) => rangeText(ms(r.low), ms(r.typical), ms(r.high));
export const PART_LABEL = (): Record<TimePart, string> => ({ weights: t("Đọc trọng số", "Reading weights"), kv: t("Đọc KV cache", "Reading the KV cache"), overhead: t("Overhead cố định mỗi token", "Fixed overhead per token") });

export function unverified(d: UiData, c: RooflineConfig): boolean {
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  return [m.status, h.status, q.entry.status, h.fields.memory_bandwidth_gbs?.status, findFit(d, c)?.status,
    ...Object.values(m.fields).map((f) => f.status)].includes("provisional");
}

export function summary(d: UiData, c: RooflineConfig, r: Roofline): string {
  const tag = unverified(d, c) ? t(` — dùng dữ liệu ${UNVERIFIED()}`, ` — uses ${UNVERIFIED()} data`) : "";
  const total = r.split.weights.typical + r.split.kv.typical + r.split.overhead.typical;
  const neck = `${t("nghẽn ở", "bound by")} ${PART_LABEL()[r.bottleneck].toLowerCase()} (${Math.round((r.split[r.bottleneck].typical / total) * 100)}%)`;
  return r.predicted
    ? `≈ ${fmtTpsRange(r.predicted)}, ${neck}${tag}`
    : `${t(`Tối đa ${fmtTpsRange(r.upper)}, thực tế chậm hơn`, `At most ${fmtTpsRange(r.upper)}, slower in practice`)}; ${neck}${tag}`;
}

// What the numbers rest on, and where they are extrapolated. Shown as a list under the chart.
export function caveats(d: UiData, c: RooflineConfig): string[] {
  const f = findFit(d, c);
  const m = d.models.find((x) => x.id === c.model)!;
  const bw = d.hardware.find((x) => x.id === c.hw)!.fields.memory_bandwidth_gbs?.value as number;
  const out: string[] = [];
  const linear = recurrentLayers(m) != null;
  if (!f) {
    const have = (d.decodeFits ?? []).map((x) => `${x.vendor} ${x.hardware_kind} + ${x.quant}`).join(", ");
    out.push(t(`${NO_FIT()}. Hiện chỉ có fit cho: ${have || "không có"}.`, `${NO_FIT()}. Fits exist only for: ${have || "none"}.`));
  } else {
    const ctx = f.gen_tokens.map((g) => g / 2).join(", ");
    out.push(t(`Fit ${f.runtime} (${f.versions.join(", ")}) đo trên ${f.models.join(", ")}, batch ${f.batches.join(", ")}, llama-bench tg${f.gen_tokens.join(", ")} (context trung bình ≈ ${ctx} token), ${f.samples} mẫu, băng thông ${f.bandwidth_gbs[0]}–${f.bandwidth_gbs[1]} GB/s. Với model khác hoặc batch > 1 là ngoại suy.`,
      `Fit ${f.runtime} (${f.versions.join(", ")}) measured on ${f.models.join(", ")}, batch ${f.batches.join(", ")}, llama-bench tg${f.gen_tokens.join(", ")} (average context ≈ ${ctx} tokens), ${f.samples} samples, bandwidth ${f.bandwidth_gbs[0]}–${f.bandwidth_gbs[1]} GB/s. Other models or batch > 1 are extrapolated.`));
    if (!f.models.includes(c.model)) out.push(t(`Model đang chọn không nằm trong số đo của fit: tốc độ dự đoán là ngoại suy.`, `The selected model is not among the fit's measurements: the predicted speed is extrapolated.`));
    if (bw < f.bandwidth_gbs[0] || bw > f.bandwidth_gbs[1]) out.push(t(`Băng thông ${bw} GB/s nằm ngoài khoảng đã đo (${f.bandwidth_gbs[0]}–${f.bandwidth_gbs[1]} GB/s): ngoại suy.`, `Bandwidth ${bw} GB/s is outside the measured range (${f.bandwidth_gbs[0]}–${f.bandwidth_gbs[1]} GB/s): extrapolated.`));
    if (c.ctx > Math.max(...f.gen_tokens)) out.push(t(`Context ${c.ctx} token lớn hơn nhiều so với lúc đo: phần đọc KV dùng cùng hệ số a với trọng số, chưa kiểm chứng ở context dài.`, `Context ${c.ctx} tokens is much longer than measured: KV reads use the same factor a as the weights, not checked at long context.`));
    if (d.speedRelErr) out.push(`${t("Dải low–high", "low–high range")}: ±${(d.speedRelErr.value * 100).toFixed(1)}% — ${t(d.speedRelErr.label, d.speedRelErr.label_en ?? d.speedRelErr.label)} (${d.speedRelErr.source}).`);
    else out.push(t("Chưa có sai số đo cho tốc độ: không vẽ đường dự đoán.", "No measured speed error yet: the prediction line is not drawn."));
  }
  if (m.fields.num_experts?.value && (m.fields.num_experts.value as number) > 1) out.push(t("MoE: chỉ tính trọng số của expert hoạt động (params_active) mỗi token.", "MoE: only the active experts' weights (params_active) count per token."));
  if (linear) out.push(t("Model có layer linear attention / Mamba2: chưa tính phần đọc trạng thái hồi quy mỗi token.", "The model has linear attention / Mamba2 layers: reading the recurrent state per token is not counted yet."));
  return out;
}

export type DetailKey = TimePart | "upper" | "predicted";

export function rooflineDetails(d: UiData, c: RooflineConfig, r: Roofline, unit: Unit): Record<DetailKey, Detail> {
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  const f = findFit(d, c);
  const bw = field(h, "memory_bandwidth_gbs");
  const bpw: Input = { name: t(`bpw (${q.id}, đo trên ${q.measured_on})`, `bpw (${q.id}, measured on ${q.measured_on})`), value: `${q.entry.value} ${q.entry.unit ?? ""}`, status: q.entry.status, sources: q.entry.sources, note: q.entry.note };
  const params = field(m, "params_active") ?? field(m, "params_total");
  const err = relErrInput(d);
  const bytes: Input[] = [
    { name: t("weightsBytes đọc mỗi token", "weightsBytes read per token"), value: fmtRange(r.weights, unit) },
    { name: `kvCacheBytes (${KV_DTYPE}, ${c.ctx} token)`, value: fmtRange(r.kv, unit) },
  ];
  const fitInputs: Input[] = f ? [
    { name: "a", value: f.a.toFixed(4), status: f.status, sources: f.sources, note: t(`fit Theil-Sen (trung vị độ dốc, ít bị một benchmark lạ kéo lệch) bằng tools/accuracy.py trên ${f.samples} benchmark (${f.runtime} ${f.versions.join(", ")}, ${f.vendor} ${f.hardware_kind}, ${f.quant})`, `Theil-Sen fit (median slope, hardly pulled by one odd benchmark) by tools/accuracy.py on ${f.samples} benchmarks (${f.runtime} ${f.versions.join(", ")}, ${f.vendor} ${f.hardware_kind}, ${f.quant})`) },
    { name: "b_s", value: `${(f.b_s * 1000).toFixed(3)} ms`, status: f.status, sources: f.sources },
  ] : [];
  const noFit = f ? undefined : t(`${NO_FIT()}. Không có hệ số a, b_s: phần này chỉ là thời gian đọc tối thiểu (a = 1, b_s = 0).`, `${NO_FIT()}. No a, b_s factors: this is only the minimum read time (a = 1, b_s = 0).`);
  const kvFields = ["num_hidden_layers", "num_key_value_heads", "head_dim", "kv_lora_rank", "qk_rope_head_dim", "sliding_window", "layer_types"]
    .map((k) => field(m, k)).filter((x): x is Input => !!x);
  const pIn = [params, bpw, bw, err].filter((x): x is Input => !!x);
  return {
    upper: {
      title: t("Trần băng thông (lý thuyết)", "Bandwidth ceiling (theoretical)"),
      formula: "decodeUpperBoundTps = memory_bandwidth_gbs × 1e9 / (weightsBytes + kvCacheBytes); weightsBytes = params_active × bpw / 8",
      inputs: [...pIn, ...bytes, { name: t("kết quả", "result"), value: fmtTpsRange(r.upper) }],
      note: t("Mỗi token phải đọc toàn bộ trọng số hoạt động và KV cache một lần; không runtime nào nhanh hơn trần này ở batch 1.", "Each token must read all active weights and the KV cache once; no runtime beats this ceiling at batch 1."),
    },
    predicted: {
      title: t("Tốc độ dự đoán (fit)", "Predicted speed (fit)"),
      formula: t("giây/token = a × (weightsBytes + kvCacheBytes) / (memory_bandwidth_gbs × 1e9) + b_s; decodeTps = 1 / giây/token", "seconds/token = a × (weightsBytes + kvCacheBytes) / (memory_bandwidth_gbs × 1e9) + b_s; decodeTps = 1 / seconds/token"),
      inputs: [...pIn, ...bytes, ...fitInputs,
        ...(d.speedRelErr ? [{ name: "speedRelErr", value: `±${(d.speedRelErr.value * 100).toFixed(1)}%`, note: `${t(d.speedRelErr.label, d.speedRelErr.label_en ?? d.speedRelErr.label)} (${d.speedRelErr.source})` }] : []),
        ...(r.predicted ? [{ name: t("kết quả", "result"), value: fmtTpsRange(r.predicted) }] : [])],
      note: noFit,
    },
    weights: {
      title: PART_LABEL().weights,
      formula: f ? "a × weightsBytes / (memory_bandwidth_gbs × 1e9)" : "weightsBytes / (memory_bandwidth_gbs × 1e9)",
      inputs: [...pIn, bytes[0], ...fitInputs.slice(0, 1), { name: t("kết quả", "result"), value: fmtMsRange(r.split.weights) }],
      note: noFit,
    },
    kv: {
      title: PART_LABEL().kv,
      formula: (f ? "a × kvCacheBytes / (memory_bandwidth_gbs × 1e9); " : "kvCacheBytes / (memory_bandwidth_gbs × 1e9); ")
        + "kvCacheBytes = Σ_layer 2 × n_kv_heads × head_dim × 2 byte (f16) × tokens_layer",
      inputs: [...kvFields, { name: "context_tokens", value: String(c.ctx) }, bytes[1], ...(bw ? [bw] : []), ...fitInputs.slice(0, 1),
        { name: t("kết quả", "result"), value: fmtMsRange(r.split.kv) }],
      note: noFit,
    },
    overhead: {
      title: PART_LABEL().overhead,
      formula: t("b_s (hằng số fit: thời gian mỗi token không phụ thuộc băng thông — khởi chạy kernel, đồng bộ, lấy mẫu)", "b_s (fit constant: per-token time that does not depend on bandwidth — kernel launches, syncs, sampling)"),
      inputs: [...fitInputs.slice(1), { name: t("kết quả", "result"), value: fmtMsRange(r.split.overhead) }],
      note: f ? undefined : t(`${NO_FIT()}. Không có b_s nên overhead không được tính (0).`, `${NO_FIT()}. No b_s, so overhead is not counted (0).`),
    },
  };
}
