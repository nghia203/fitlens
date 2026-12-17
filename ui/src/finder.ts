// View "Máy của tôi chạy được model nào?" (reverse search): pure view-model. For one hardware and one context, every model gets
// the best quant that surely fits, the longest context at that quant and the decode speed. No formula here: memory is fitMemory,
// the longest context is curve.ts maxContext (bisection on fitMemory), speed is roofline.ts buildRoofline. buildFinder runs in the worker.
import type { FitResult, Verdict } from "../../engine/src/fit.ts";
import type { Range } from "../../engine/src/memory.ts";
import { maxContext } from "./curve.ts";
import { fitInput, gpuCount, UNVERIFIED, type Config, type ModelRec, type UiData } from "./fitbar.ts";
import { fitOnGpus } from "./gpugrid.ts";
import { buildRoofline, rooflineInput } from "./roofline.ts";
import { isLocal, LOCAL_QUANT } from "./gguf.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Máy của tôi chạy được model nào?", "What can my hardware run?");
// "auto": the highest quant that surely fits, up to AUTO_MAX (F16 only when picked by hand: it doubles memory and halves speed).
export const AUTO = "auto";
export const AUTO_MAX = "Q8_0";

export interface FinderConfig extends Omit<Config, "model" | "quant"> { quant: string }
export interface Speed { value: Range; kind: "predicted" | "ceiling" }
export interface FinderRow {
  model: string;
  variants: string[]; // other repos of the same weights (FP8, NVFP4, GPTQ… builds): same GGUF, so one row
  quant: string; // the quant the row is about (auto: the chosen one; none fits: the smallest)
  verdict: Verdict;
  ctx: number; // context the verdict is for: the asked one, cut to the model's max_context
  ctxCut: boolean;
  fit: FitResult;
  maxCtx: { sure: number | null; typical: number | null; modelMax: number }; // longest context at this quant: high end / typical of the range
  speed: Speed | null; // decode at ctx, batch 1; null when the hardware has no bandwidth
  params: number | null; active: number | null; moe: boolean;
  unverified: boolean; // the model profile has provisional values (hardware and quant: sharedUnverified)
  warning: boolean;
}

// Quant ids ordered from most to fewest bits per weight.
export function quantsDesc(d: UiData): string[] {
  return d.quants.filter((q) => q.id !== LOCAL_QUANT).sort((a, b) => (b.entry.value as number) - (a.entry.value as number)).map((q) => q.id);
}

// The quants auto mode tries, best first: every quant at or below AUTO_MAX's bits.
export function autoQuants(d: UiData): string[] {
  const bpw = new Map(d.quants.map((q) => [q.id, q.entry.value as number]));
  const cap = bpw.get(AUTO_MAX) ?? Infinity;
  return quantsDesc(d).filter((id) => bpw.get(id)! <= cap);
}

// Repos that only re-package the same weights in another format: the suffix goes, the rest of the name must match.
const PACKAGING = /[-_](fp8|nvfp4(-qad)?|mxfp4|gptq-int4|awq|bf16|qat-q4_0-unquantized|qat-w4a16-ct)$/i;
export function baseName(id: string): string {
  let n = (id.split("/").pop() ?? id).toLowerCase();
  for (let prev = ""; prev !== n;) { prev = n; n = n.replace(PACKAGING, ""); }
  return n;
}
const sizeOf = (m: ModelRec) => (m.fields.params_language?.value ?? m.fields.params_total?.value) as number | undefined;
// Same base name and parameter counts within 1%: one row, the shortest verified id first.
export function groupVariants(models: ModelRec[]): { main: ModelRec; variants: string[] }[] {
  const groups = new Map<string, ModelRec[]>();
  for (const m of models) {
    const key = baseName(m.id), list = groups.get(key);
    if (list) list.push(m); else groups.set(key, [m]);
  }
  const out: { main: ModelRec; variants: string[] }[] = [];
  for (const list of groups.values()) {
    // The original release first: no packaging suffix, then a BF16 upload, then verified, then the shortest id.
    const pref = (m: ModelRec) => { const n = (m.id.split("/").pop() ?? "").toLowerCase(); return n === baseName(m.id) ? 0 : /[-_]bf16$/.test(n) ? 1 : 2; };
    list.sort((a, b) => pref(a) - pref(b) || Number(b.status === "verified") - Number(a.status === "verified") || a.id.length - b.id.length || a.id.localeCompare(b.id));
    const rest = [...list];
    while (rest.length) {
      const main = rest.shift()!, s = sizeOf(main);
      const same = rest.filter((m) => { const x = sizeOf(m); return s != null && x != null && Math.abs(x - s) <= 0.01 * s; });
      for (const m of same) rest.splice(rest.indexOf(m), 1);
      out.push({ main, variants: same.map((m) => m.id) });
    }
  }
  return out;
}

// Unverified inputs of one row's model; the hardware and the quant are the same for many rows, so sharedUnverified names them once.
const PROVISIONAL = (m: ModelRec) => [m.status, ...Object.values(m.fields).map((f) => f.status)].includes("provisional");
export function sharedUnverified(d: UiData, hw: string, quants: string[]): string[] {
  const h = d.hardware.find((x) => x.id === hw);
  const out = h && [h.status, h.fields.memory_gb?.status, h.fields.memory_bandwidth_gbs?.status, h.fields.gpu_memory_fraction_default?.status].includes("provisional") ? [h.name] : [];
  for (const id of quants) if (d.quants.find((x) => x.id === id)?.entry.status === "provisional") out.push(t(`bpw của ${id}`, `${id} bpw`));
  return out;
}

// n identical GPUs (c.ngpu): fit and longest context on llama.cpp's layer split. The speed stays one GPU's: the split runs the GPUs in turn.
function row(d: UiData, c: FinderConfig, m: ModelRec, variants: string[], n: number): FinderRow | null {
  const modelMax = (m.fields.max_context?.value as number | undefined) ?? c.ctx;
  const ctx = Math.min(c.ctx, modelMax);
  // A file from the user's machine is about its own quant; the GGUF quant is about that file only.
  const tries = isLocal(m.id) ? [LOCAL_QUANT] : c.quant === AUTO ? autoQuants(d) : [c.quant];
  type Try = { quant: string; fit: FitResult };
  let pick: Try | null = null, tight: Try | null = null, last: Try | null = null;
  for (const quant of tries) {
    let fit: FitResult;
    try { fit = fitOnGpus(fitInput(d, { ...c, model: m.id, quant, ctx }), n).fit; } catch { return null; } // a shape the engine refuses: no row
    last = { quant, fit };
    if (fit.verdict === "fits") { pick = last; break; }
    if (fit.verdict === "tight" && !tight) tight = last;
  }
  const best = pick ?? tight ?? last;
  if (!best) return null;
  const input = fitInput(d, { ...c, model: m.id, quant: best.quant, ctx });
  const maxCtx = { sure: maxContext(input, "high", modelMax, n), typical: maxContext(input, "typical", modelMax, n), modelMax };
  let speed: Speed | null = null;
  try {
    const r = buildRoofline(rooflineInput(d, { model: m.id, hw: c.hw, quant: best.quant, ctx, ub: c.ub, swa: c.swa, nku: c.nku }), 1);
    speed = r.predicted ? { value: r.predicted, kind: "predicted" } : { value: r.upper, kind: "ceiling" };
  } catch { /* no bandwidth or max_context in the profiles: no speed */ }
  const f = (k: string) => m.fields[k]?.value as number | undefined;
  return {
    model: m.id, variants, quant: best.quant, verdict: best.fit.verdict, ctx, ctxCut: ctx < c.ctx, fit: best.fit, maxCtx, speed,
    params: f("params_total") ?? null, active: f("params_active") ?? null, moe: (f("num_experts") ?? 0) > 1,
    unverified: PROVISIONAL(m), warning: !!m.warning,
  };
}

export function buildFinder(d: UiData, c: FinderConfig): FinderRow[] {
  const n = gpuCount(d, c);
  return groupVariants(d.models).map(({ main, variants }) => row(d, c, main, variants, n)).filter((r): r is FinderRow => r != null);
}

export type SortKey = "size" | "speed" | "ctx";
const RANK: Record<Verdict, number> = { fits: 0, tight: 1, no_fit: 2 };
// Fits first, then tight, then no fit; inside each group by the chosen key (largest model, fastest, longest context).
export function sortRows(rows: FinderRow[], key: SortKey): FinderRow[] {
  const v = (r: FinderRow) => key === "speed" ? r.speed?.value.typical ?? -1 : key === "ctx" ? r.maxCtx.sure ?? r.maxCtx.typical ?? -1 : r.params ?? -1;
  return [...rows].sort((a, b) => RANK[a.verdict] - RANK[b.verdict] || v(b) - v(a) || a.model.localeCompare(b.model));
}

export function counts(rows: FinderRow[]): Record<Verdict, number> {
  const out: Record<Verdict, number> = { fits: 0, tight: 0, no_fit: 0 };
  for (const r of rows) out[r.verdict]++;
  return out;
}

// Text filter on the model id and its variants: every word must appear ("qwen 27b").
export function matches(r: FinderRow, q: string): boolean {
  const hay = [r.model, ...r.variants].join(" ").toLowerCase();
  return q.toLowerCase().split(/\s+/).filter(Boolean).every((w) => hay.includes(w));
}

export const SPEED_NOTE = () => t("Tốc độ sinh token, batch 1, KV f16. “≤” là trần lý thuyết (đọc trọng số + KV ở băng thông tối đa) khi chưa có số đo cho phần cứng và quant này; thực tế chậm hơn.",
  "Generation speed, batch 1, f16 KV. “≤” is the theoretical ceiling (reading weights + KV at full bandwidth) when there are no measurements for this hardware and quant; real speed is lower.");
export const unverifiedTag = () => UNVERIFIED();
