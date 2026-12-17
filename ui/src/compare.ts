// View 8 "Chọn cấu hình nào?": 1–3 configurations side by side on one scale. Pure glue over views 1, 2 and 7:
// buildView (fitbar.ts), buildCurve / maxContextText (curve.ts), buildRoofline / rooflineDetails (roofline.ts).
// No formula here; only differences against the pinned configuration and the shared axis maxima.
import { buildView, fmt, fmtRange, gpuCount, rangeText, type Config, type Detail, type UiData, type Unit, type View } from "./fitbar.ts";
import { maxContextText, tok, type CurveResult } from "./curve.ts";
import { caveats, fmtTpsRange, KV_DTYPE, rooflineDetails, unverified as speedUnverified, type Roofline } from "./roofline.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Chọn cấu hình nào?", "Which setup should I pick?");
export const MAX_CONFIGS = 3;

// ngpu: that many of `hw` (identical GPUs, llama.cpp's layer split), always 1 on unified memory.
export interface CompareConfig { model: string; hw: string; quant: string; ctx: number; ngpu: number }
export type Key = keyof CompareConfig;
export const KEYS: Key[] = ["model", "hw", "quant", "ctx", "ngpu"];
export const KEY_LABEL = (): Record<Key, string> => ({ model: "Model", hw: t("Phần cứng", "Hardware"), quant: t("Quant trọng số", "Weight quant"), ctx: t("Context (token)", "Context (tokens)"), ngpu: t("Số GPU", "GPUs") });

// Speed fits are measured at batch 1 with f16 KV (view 7), so memory is read the same way here.
export const asConfig = (c: CompareConfig): Config => ({ ...c, kv: KV_DTYPE, seq: 1 });

// URL: one `c=model,hw,quant,ctx[,ngpu]` per column (ids have no commas; ngpu only above 1, so older links still read), `pin=<index>`.
export function parseConfigs(q: URLSearchParams, d: UiData): { configs: CompareConfig[]; pin: number } {
  const pick = (v: string | undefined, ids: string[]) => (v && ids.includes(v) ? v : ids[0]);
  const raw = q.getAll("c").slice(0, MAX_CONFIGS);
  const configs = (raw.length ? raw : [""]).map((s) => {
    const [model, hw, quant, ctx, ngpu] = s.split(",");
    const id = pick(hw, d.hardware.map((h) => h.id));
    return {
      model: pick(model, d.models.map((m) => m.id)),
      hw: id,
      quant: pick(quant, d.quants.map((x) => x.id)),
      ctx: Number(ctx) > 0 ? Math.floor(Number(ctx)) : 4096,
      ngpu: gpuCount(d, { hw: id, ngpu: Number(ngpu) }),
    };
  });
  const pin = Number(q.get("pin"));
  return { configs, pin: Number.isInteger(pin) && pin >= 0 && pin < configs.length ? pin : 0 };
}
export const configParams = (configs: CompareConfig[], pin: number): [string, string][] =>
  [...configs.map((c): [string, string] => ["c", [c.model, c.hw, c.quant, c.ctx, ...(c.ngpu > 1 ? [c.ngpu] : [])].join(",")]), ["pin", String(pin)]];

// "Thêm cấu hình" = a copy of the pinned one, so the user changes one thing and sees what it does.
export const addConfig = (configs: CompareConfig[], pin: number) =>
  configs.length >= MAX_CONFIGS ? configs : [...configs, { ...configs[pin] }];
export const diffKeys = (c: CompareConfig, pinned: CompareConfig) => KEYS.filter((k) => c[k] !== pinned[k]);

const MINUS = "−";
const sign = (x: number) => (x > 0 ? "+" : x < 0 ? MINUS : "±");
// Difference of typical values: bytes as an amount in the chosen unit, the rest as a percentage. "" = no pinned value to compare.
export function fmtDelta(x: number | null, base: number | null, kind: "bytes" | "pct", unit: Unit): string {
  if (x == null || base == null) return "";
  if (kind === "bytes") { const s = fmt(Math.abs(x - base), unit); return `${s.startsWith("0.0 ") ? "±" : sign(x - base)}${s}`; }
  if (base === 0) return "";
  const p = Math.round(((x - base) / base) * 100);
  return `${sign(p)}${Math.abs(p)}%`;
}

export type DetailKey = "mem.weights" | "mem.kv" | "mem.recurrent" | "mem.overhead" | "mem.free" | "maxctx"
  | "speed.upper" | "speed.predicted" | "speed.weights" | "speed.kv" | "speed.overhead";
export interface Column {
  config: CompareConfig;
  view: View; // view 1 at the chosen context: verdict, bar segments, used band, capacity
  max: CurveResult["max"]; maxText: ReturnType<typeof maxContextText>; // view 2
  roof: Roofline; // view 7: ceiling always, prediction only with a fit
  caveats: string[];
  unverified: boolean;
  details: Record<DetailKey, Detail>;
}

// curve comes from buildCurve on gpuCount(d, c) GPUs. The speed stays one card's: the GPUs of a layer split run in turn.
export function buildColumn(d: UiData, c: CompareConfig, curve: CurveResult, roof: Roofline, unit: Unit): Column {
  const view = buildView(d, asConfig(c), curve.at, unit), n = gpuCount(d, c);
  const stack = (x: Detail): Detail => (n > 1 ? { ...x, note: `${x.note ? `${x.note} ` : ""}${t(`Trên ${n} GPU chia layer, các GPU chạy lần lượt nên tốc độ như một card (chưa tính thời gian chuyển dữ liệu giữa GPU).`, `On ${n} GPUs splitting the layers, the GPUs run in turn, so the speed is one card's (passing data between GPUs not counted).`)}` } : x);
  const m = d.models.find((x) => x.id === c.model)!;
  const sp = rooflineDetails(d, c, roof, unit);
  const v = view.details;
  const mx = curve.max;
  return {
    config: c, view, max: mx, maxText: maxContextText(mx), roof, caveats: caveats(d, c),
    unverified: view.unverified || speedUnverified(d, c),
    details: {
      "mem.weights": v.weights, "mem.kv": v.kv, "mem.recurrent": v.recurrent, "mem.overhead": v.overhead, "mem.free": v.free,
      maxctx: {
        title: t("Context tối đa", "Max context"),
        formula: t("context lớn nhất trong [1, max_context] sao cho tổng dùng (trọng số + KV + trạng thái hồi quy) ≤ capacity; tìm bằng chia đôi trên engine fitMemory, mỗi cận low / typical / high một lần", "the largest context in [1, max_context] such that total use (weights + KV + recurrent state) ≤ capacity; found by bisection on the engine's fitMemory, once per low / typical / high bound")
          + (n > 1 ? t(`; trên ${n} GPU: cả tổng và từng GPU theo cách llama.cpp chia layer`, `; on ${n} GPUs: the sum and each GPU of llama.cpp's layer split`) : ""),
        inputs: [...(m.fields.max_context ? [{ name: "max_context", value: String(m.fields.max_context.value), status: m.fields.max_context.status, sources: m.fields.max_context.sources }] : []),
          ...v.free.inputs, { name: t("kết quả", "result"), value: mx.low == null ? t("không vừa", "does not fit") : `${rangeText(mx.high == null ? "—" : tok(mx.high), mx.typical == null ? "—" : tok(mx.typical), tok(mx.low))} token` }],
        note: t("Cận low của bộ nhớ (lạc quan) cho context lớn nhất; cận high (bi quan) cho context nhỏ nhất.", "The low memory bound (optimistic) gives the largest context; the high bound (pessimistic) the smallest."),
      },
      "speed.upper": stack(sp.upper), "speed.predicted": stack(sp.predicted), "speed.weights": sp.weights, "speed.kv": sp.kv, "speed.overhead": sp.overhead,
    },
  };
}

// One scale for every column: bytes axis to the largest capacity/used.high, speed axis to the largest ceiling or prediction.
export function sharedScale(cols: Column[]): { bytes: number; tps: number } {
  return {
    bytes: Math.max(...cols.map((c) => c.view.scaleMax)),
    tps: Math.max(...cols.flatMap((c) => [c.roof.upper.high, c.roof.predicted?.high ?? 0])),
  };
}

// The rows each column shows, with its difference to the pinned column (empty on the pinned column itself).
export interface Row { key: DetailKey; label: string; value: string; delta: string }
export function rows(col: Column, pinned: Column, unit: Unit, isPinned: boolean): Row[] {
  const dl = (x: number | null, b: number | null, k: "bytes" | "pct") => (isPinned ? "" : fmtDelta(x, b, k, unit));
  const r = col.roof, p = pinned.roof;
  const free = col.view.capacity - col.view.band.typical, pFree = pinned.view.capacity - pinned.view.band.typical;
  return [
    { key: "mem.weights", label: t("Trọng số", "Weights"), value: col.view.segments[0].text, delta: dl(col.view.segments[0].to, pinned.view.segments[0].to, "bytes") },
    { key: "mem.free", label: t("Tổng dùng", "Total used"), value: fmtRange(col.view.band, unit), delta: dl(col.view.band.typical, pinned.view.band.typical, "bytes") },
    { key: "mem.free", label: free >= 0 ? t("Còn trống (điển hình)", "Free (typical)") : t("Thiếu (điển hình)", "Short (typical)"), value: fmt(Math.abs(free), unit), delta: dl(free, pFree, "bytes") },
    { key: "maxctx", label: t("Context tối đa", "Max context"), value: col.maxText.text, delta: dl(col.max.typical, pinned.max.typical, "pct") },
    { key: "speed.predicted", label: t("Tốc độ decode dự đoán", "Predicted decode speed"),
      value: r.predicted ? fmtTpsRange(r.predicted) : t("Chưa có số đo cho phần cứng/quant này — chỉ có trần lý thuyết", "No measurements for this hardware/quant yet — only the theoretical ceiling"),
      delta: dl(r.predicted?.typical ?? null, p.predicted?.typical ?? null, "pct") },
    { key: "speed.upper", label: t("Trần băng thông (lý thuyết)", "Bandwidth ceiling (theoretical)"), value: fmtTpsRange(r.upper), delta: dl(r.upper.typical, p.upper.typical, "pct") },
  ];
}
