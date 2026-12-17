// Small pure helpers shared by the app (web/) and the search-engine pages: defaults, query parsing, names and meta lines, number formats,
// the verdict of one config. No DOM and no memory arithmetic here: numbers come from the engine and the view-models.
import { fitMemory } from "../../engine/src/fit.ts";
import type { Verdict } from "../../engine/src/fit.ts";
import type { Range } from "../../engine/src/memory.ts";
import { fitInput, gpuCount, UNVERIFIED, type Config, type Detail, type HardwareRec, type ModelRec, type UiData, type Unit } from "./fitbar.ts";
import { lang, t, type Lang } from "./i18n.ts";

// The configuration the design opens on when the URL has none.
export const DEFAULTS = { model: "google/gemma-4-31B-it", hw: "nvidia-rtx-4090", quant: "Q4_K_M", ctx: 32768 };
export function pickId(q: URLSearchParams, key: string, ids: string[], fallback?: string): string {
  const v = q.get(key);
  return v && ids.includes(v) ? v : fallback && ids.includes(fallback) ? fallback : ids[0];
}
export const posInt = (q: URLSearchParams, key: string, dflt: number, min = 1) => {
  const v = q.get(key);
  return v !== null && v !== "" && Number(v) >= min ? Math.floor(Number(v)) : dflt;
};

export type V = "fits" | "tight" | "nofit";
export const vcls = (v: Verdict | string): V => (v === "no_fit" || v === "nofit" ? "nofit" : v === "fits" ? "fits" : "tight");
const VERDICT = (): Record<V, string> => ({ fits: t("Chạy vừa", "Fits"), tight: t("Hơi sát", "Tight"), nofit: t("Không chạy vừa", "Doesn't fit") });
export const verdictLabel = (v: Verdict | string) => VERDICT()[vcls(v)];

// Hardware names carry a Vietnamese note in brackets ("GPU 80 nhân", "một GPU"); English pages translate it.
// "2 × RTX 3090" on a stack of c.ngpu cards (the views with a GPU count), else the short name.
export const stackName = (d: UiData, c: Pick<Config, "ngpu">, h: HardwareRec) => { const n = gpuCount(d, { hw: h.id, ngpu: c.ngpu }); return (n > 1 ? `${n} × ` : "") + shortHw(h); };
export const shortHw = (h: HardwareRec, l: Lang = lang()) => {
  const s = h.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").replace("AMD Radeon ", "").replace(" (cấu hình cao nhất)", "").replace(" Generation", "");
  return l === "vi" ? s : s.replace(/\(GPU (\d+) nhân\)/, "($1-core GPU)").replace("(một GPU)", "(single GPU)");
};
export const modelName = (id: string) => id.split("/").pop() ?? id;
export const modelLogo = (id: string) => (id.split("/")[0][0] ?? "?").toUpperCase();
const B = (n: number) => (n >= 10e9 ? `${Math.round(n / 1e9)}B` : `${+(n / 1e9).toFixed(1)}B`);
export function modelMeta(m: ModelRec): string {
  const f = (k: string) => m.fields[k]?.value as number | undefined;
  const total = f("params_total"), act = f("params_active"), max = f("max_context");
  const kind = (f("num_experts") ?? 0) > 1 ? (act ? `MoE A${B(act)}` : "MoE") : "dense";
  return [total ? B(total) : null, kind, max ? `${ctxLabel(max)} ctx` : null].filter(Boolean).join(" · ");
}
export function hwMeta(h: HardwareRec): string {
  const gb = h.fields.memory_gb?.value as number | undefined, bw = h.fields.memory_bandwidth_gbs?.value as number | undefined;
  return [gb != null ? `${gb} GB` : null, bw != null ? `${bw} GB/s` : null].filter(Boolean).join(" · ");
}
export const ctxLabel = (n: number) => (n >= 2 ** 20 && n % 2 ** 20 === 0 ? `${n / 2 ** 20}M` : n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));
export const gbNum = (bytes: number, unit: Unit) => bytes / (unit === "GB" ? 1e9 : 2 ** 30);
export const num1 = (bytes: number, unit: Unit) => gbNum(bytes, unit).toFixed(1);
// One number when both ends round to the same value (KV cache has no measured error): "0.8 – 0.8 GB" says nothing.
export const rangeGB = (r: Range, unit: Unit) => (num1(r.low, unit) === num1(r.high, unit) ? `${num1(r.low, unit)} ${unit}` : `${num1(r.low, unit)} – ${num1(r.high, unit)} ${unit}`);
export const FEATURED = ["nvidia-h100-sxm", "nvidia-rtx-5090", "nvidia-rtx-4090", "nvidia-rtx-3090", "amd-rx-7900-xtx", "apple-m3-ultra-80c", "apple-m4-max", "nvidia-a100-sxm4-40gb"];

// Verdict of one config, computed on the main thread (one fitMemory call; used for badges in lists and suggestions).
export function quickFit(d: UiData, c: Config) {
  try { return fitMemory(fitInput(d, c)); } catch { return null; }
}

// Track scale of a fit bar: capacity rounded up to a multiple of 8 (16 past 48, 64 past 192) in the current unit.
export function niceScale(bytes: number, unit: Unit): number {
  const g = gbNum(bytes, unit), step = g <= 48 ? 8 : g <= 192 ? 16 : 64;
  return Math.max(step, Math.ceil(g / step) * step) * (unit === "GB" ? 1e9 : 2 ** 30);
}

// An option of the model and hardware pickers (web/src/lib/items.ts builds them).
export interface PickItem { id: string; main: string; meta?: string; group: string; logo?: string | null; ic?: string; keywords?: string }
export const HW_TABS = () => [
  { id: "all", label: t("Tất cả", "All"), test: () => true },
  { id: "nvidia", label: "NVIDIA", test: (it: PickItem) => it.group.startsWith("NVIDIA") },
  { id: "amd", label: "AMD", test: (it: PickItem) => it.group.startsWith("AMD") },
  { id: "apple", label: "Apple", test: (it: PickItem) => it.group.startsWith("Apple") },
];

// Where an Inspector input comes from, in a word.
export const sourceLabel = (i: Detail["inputs"][number]) => {
  const s = i.sources?.[0];
  if (s) {
    const u = s.url.toLowerCase();
    if (u.startsWith("gguf:")) return t("file GGUF", "GGUF file");
    return u.includes("config.json") ? "config.json" : u.includes("huggingface.co") ? "Hugging Face" : u.includes("github.com/ggml-org/llama.cpp") ? "llama.cpp"
      : u.includes("github.com/vllm") ? "vLLM" : (() => { try { return new URL(s.url).hostname.replace(/^www\./, ""); } catch { return t("nguồn", "source"); } })();
  }
  return i.status === "provisional" ? UNVERIFIED() : /context|sequences|kv_dtype|bạn/.test(i.name) ? t("bạn chọn", "your choice") : i.name === "relErr" ? t("mặc định", "default") : "";
};
