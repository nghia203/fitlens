// DOM components of the FitLens 2026 design (Button, VerdictBadge, FitBar, pickers, Segmented, ContextSlider, Inspector content…).
// Shared by the app shell, the eight views and the landing page. No memory arithmetic here: numbers come from the engine and the view-models.
import { fitMemory } from "../../engine/src/fit.ts";
import type { Verdict } from "../../engine/src/fit.ts";
import type { Range } from "../../engine/src/memory.ts";
import { fitInput, fmt, UNVERIFIED, type Config, type Detail, type HardwareRec, type ModelRec, type UiData, type Unit } from "./fitbar.ts";
import { byGeneration, familyOf, hwGroup } from "./picker.ts";
import { ICONS } from "./icons.ts";

export const SVG_NS = "http://www.w3.org/2000/svg";
type Kid = Node | string | null | undefined | false;
type Props<K extends keyof HTMLElementTagNameMap> = Partial<Omit<HTMLElementTagNameMap[K], "style">> & { style?: string; [k: `data-${string}` | `aria-${string}`]: string | undefined };

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Props<K> = {} as Props<K>, ...kids: Kid[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k === "style" || k.startsWith("data-") || k.startsWith("aria-") || k === "role") e.setAttribute(k, String(v));
    else (e as unknown as Record<string, unknown>)[k] = v;
  }
  e.append(...(kids.filter((k) => k != null && k !== false) as (Node | string)[]));
  return e;
}
export function svg(tag: string, attrs: Record<string, string | number | undefined> = {}, ...kids: (Node | string)[]): SVGElement {
  const e = document.createElementNS(SVG_NS, tag) as SVGElement;
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, String(v));
  e.append(...kids);
  return e;
}
export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export function icon(name: string, size = 16): SVGElement {
  const s = svg("svg", { class: "i", width: size, height: size, viewBox: "0 0 24 24", "aria-hidden": "true" });
  s.innerHTML = ICONS[name] ?? "";
  return s;
}

// ───────── data helpers ─────────
export async function loadData(): Promise<UiData> {
  const r = await fetch(new URL("./data.json", import.meta.url));
  if (!r.ok) throw new Error(`không tải được data.json (${r.status})`);
  const d: UiData = await r.json();
  if (d.trending?.length) DEFAULTS.model = d.trending[0]; // first visit opens on the top trending model; URL / saved choice still win
  // and on the strongest hardware: highest memory bandwidth, then most memory (H200 SXM today).
  const bw = (h: HardwareRec) => [Number(h.fields.memory_bandwidth_gbs?.value ?? 0), Number(h.fields.memory_gb?.value ?? 0)];
  const top = d.hardware.reduce<HardwareRec | null>((a, h) => (!a || bw(h)[0] > bw(a)[0] || (bw(h)[0] === bw(a)[0] && bw(h)[1] > bw(a)[1]) ? h : a), null);
  if (top) DEFAULTS.hw = top.id;
  return d;
}

// One worker per file for the whole session (views come and go in the one app); each request gets its own id.
const asks = new Map<string, ReturnType<typeof makeAskNew>>();
export const makeAsk = (file: string) => asks.get(file) ?? (asks.set(file, makeAskNew(file)), asks.get(file)!);
function makeAskNew(file: string) {
  const worker = new Worker(new URL(file, import.meta.url), { type: "module" });
  let reqId = 0;
  return function ask<T>(msg: object = {}): Promise<T> {
    const id = ++reqId;
    return new Promise((resolve, reject) => {
      const on = (e: MessageEvent) => {
        if (e.data.id !== id) return;
        worker.removeEventListener("message", on);
        e.data.error ? reject(new Error(e.data.error)) : resolve(e.data);
      };
      worker.addEventListener("message", on);
      worker.postMessage({ id, ...msg });
    });
  };
}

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
const VERDICT: Record<V, [string, string]> = { fits: ["Chạy vừa", "check"], tight: ["Hơi sát", "equal-approximately"], nofit: ["Không chạy vừa", "x"] };
export const verdictLabel = (v: Verdict | string) => VERDICT[vcls(v)][0];

export const shortHw = (h: HardwareRec) =>
  h.name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").replace("AMD Radeon ", "").replace(" (cấu hình cao nhất)", "").replace(" Generation", "");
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

// ───────── small components ─────────
export function badge(v: Verdict | string, text?: string): HTMLElement {
  if (v === "accent") return el("span", { className: "badge accent" }, text ?? "");
  const k = vcls(v);
  return el("span", { className: `badge ${k}` }, icon(VERDICT[k][1], 12), text ?? VERDICT[k][0]);
}
export function verdictIcon(v: Verdict | string, large = false): HTMLElement {
  const k = vcls(v);
  return el("span", { className: `verdict-icon ${k}${large ? " l" : ""}`, "aria-hidden": "true" }, icon(VERDICT[k][1], 20));
}
export const provisionalBadge = () => el("span", { className: "badge", title: "Có đầu vào chưa có số đo thật hoặc chưa qua kiểm chứng" }, icon("info", 12), "Dữ liệu chưa xác minh");
export function btn(label: string | null, opts: { kind?: string; ic?: string; icR?: string; onclick?: () => void; title?: string; href?: string } = {}): HTMLElement {
  const cls = `btn${opts.kind ? " " + opts.kind : ""}${label ? "" : " icon"}`;
  const kids = [opts.ic ? icon(opts.ic) : null, label, opts.icR ? icon(opts.icR) : null];
  if (opts.href) return el("a", { className: cls, href: opts.href, title: opts.title, "aria-label": label ? undefined : opts.title }, ...kids);
  return el("button", { type: "button", className: cls, onclick: opts.onclick, title: opts.title, "aria-label": label ? undefined : opts.title }, ...kids);
}
export const logo = (href = "./") => el("a", { className: "logo", href, "aria-label": "FitLens, về trang chủ" },
  el("span", { className: "logo-mark", "aria-hidden": "true" }, el("i"), el("i"), el("i")), el("span", { textContent: "FitLens" }));
export function swatch(part: string) { return el("i", { className: `sw sw-${part}`, "aria-hidden": "true" }); }

// Stat card: label with icon, big number, sub line. setValue tweens the number (150 ms) unless motion is reduced.
export function statCard(label: string, ic: string | null, value: string, sub: string, opts: { dot?: V; color?: V; onclick?: () => void; mono?: boolean } = {}): HTMLElement {
  const v = el("div", { className: `stat-value${opts.color ? " c-" + opts.color : ""}` });
  tween(v, value);
  const head = el("div", { className: "stat-label" }, opts.dot ? el("span", { className: `dot ${opts.dot}` }) : ic ? icon(ic, 14) : null, label);
  const kids = [head, v, el("div", { className: `stat-sub${opts.mono ? " mono" : ""}`, textContent: sub })];
  return opts.onclick ? el("button", { type: "button", className: "card stat", onclick: opts.onclick }, ...kids) : el("div", { className: "card stat" }, ...kids);
}

const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
// Sets text; when the old and new text are the same number with the same suffix, counts quickly from one to the other.
export function tween(e: HTMLElement, text: string) {
  const re = /^(-?[\d,]*\.?\d+)(.*)$/;
  const a = re.exec(e.textContent ?? ""), b = re.exec(text);
  e.textContent = text;
  if (!a || !b || a[2] !== b[2] || reduce()) return;
  const from = Number(a[1].replace(/,/g, "")), to = Number(b[1].replace(/,/g, "")), dec = (b[1].split(".")[1] ?? "").length;
  if (from === to || !isFinite(from) || !isFinite(to)) return;
  const t0 = performance.now();
  const step = (t: number) => {
    const k = Math.min(1, (t - t0) / 150);
    if (e.textContent !== text && k > 0 && (e as unknown as { _tw?: number })._tw !== t0) return;
    (e as unknown as { _tw?: number })._tw = t0;
    e.textContent = k < 1 ? (from + (to - from) * k).toFixed(dec) + b[2] : text;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ───────── FitBar ─────────
// Track = capacity scale rounded up to a multiple of 8 (16 past 48) in the current unit; segments side by side; 2 px capacity line with its
// label above; the lo–hi bracket below. Segment > 150 px shows name + value, 64–150 px value only, smaller none (the legend carries it).
export interface FitBarSeg { part: "weights" | "kv" | "recurrent"; label: string; from: number; to: number }
export interface FitBarOpts {
  segments: FitBarSeg[]; capacity: number; band: Range; unit: Unit; capLabel: string; scale?: number; height?: number;
  ticks?: boolean; selected?: string | null; onPick?: (part: string) => void; showBand?: boolean;
}
export function niceScale(bytes: number, unit: Unit): number {
  const g = gbNum(bytes, unit), step = g <= 48 ? 8 : g <= 192 ? 16 : 64;
  return Math.max(step, Math.ceil(g / step) * step) * (unit === "GB" ? 1e9 : 2 ** 30);
}
export function fitBar(o: FitBarOpts): HTMLElement {
  const H = o.height ?? 56, top = 24, showBand = o.showBand ?? true;
  const S = o.scale ?? niceScale(Math.max(o.capacity, o.band.high), o.unit);
  const pc = (b: number) => `${Math.min(100, (b / S) * 100)}%`;
  const box = el("div", { className: "fitbar", role: "img", "aria-label": `${o.capLabel}. Cần ${rangeGB(o.band, o.unit)}.`,
    style: `height:${top + H + (showBand ? 36 : o.ticks ? 24 : 4)}px` });
  const track = el("div", { className: "fb-track", style: `top:${top}px;height:${H}px` });
  const segs = o.segments.filter((s) => s.to > s.from).map((s) => {
    const props = { className: `fb-seg ${s.part}${o.selected === s.part ? " sel" : ""}`, style: `left:${pc(s.from)};width:${pc(s.to - s.from)}`, title: `${s.label}: ${fmt(s.to - s.from, o.unit)}` };
    const e = o.onPick ? el("button", { ...props, type: "button", onclick: () => o.onPick!(s.part), "aria-label": props.title }) : el("div", props);
    (e as HTMLElement).dataset.v = String(s.to - s.from);
    (e as HTMLElement).dataset.l = s.label;
    return e as HTMLElement;
  });
  track.append(...segs);
  const capX = (o.capacity / S) * 100;
  const capLabel = el("div", { className: "fb-cap-label", textContent: o.capLabel, style: capX > 55 ? `right:${100 - capX}%;margin-right:-1px;text-align:right` : `left:${capX}%;margin-left:8px` });
  if (capX > 55) capLabel.style.right = `calc(${100 - capX}% + 8px)`;
  box.append(capLabel, track, el("div", { className: "fb-cap", style: `left:calc(${pc(o.capacity)} - 1px);top:${top - 6}px;height:${H + 12}px` }));
  if (showBand) {
    const hi = Math.min(o.band.high, S);
    box.append(el("div", { className: "fb-band", style: `left:${pc(o.band.low)};width:${pc(hi - o.band.low)};top:${top + H + 8}px` }),
      el("span", { className: "fb-band-label", style: `left:${pc(o.band.low)};top:${top + H + 20}px`, textContent: `dải ${rangeGB(o.band, o.unit)}` }));
  } else if (o.ticks) {
    const g = gbNum(S, o.unit), ax = el("div", { style: `position:absolute;left:0;right:0;top:${top + H + 8}px;height:14px` });
    for (let k = 0; k <= 4; k++) ax.append(el("span", { className: "fb-tick", style: `left:${k * 25}%`, textContent: `${+(g * k / 4).toFixed(1)}` }));
    box.append(ax);
  }
  // Labels depend on the drawn width: set them once laid out and again on resize.
  const label = () => {
    const w = track.clientWidth;
    for (const s of segs) {
      const px = (Number(s.dataset.v) / S) * w, val = num1(Number(s.dataset.v), o.unit);
      s.replaceChildren(...(px > 150 ? [el("span", { className: "fb-seg-label", textContent: s.dataset.l! }), el("span", { className: "fb-seg-val", textContent: `${val} ${o.unit}` })]
        : px > 64 ? [el("span", { className: "fb-seg-val", textContent: val })] : []));
    }
  };
  requestAnimationFrame(label);
  new ResizeObserver(label).observe(track);
  return box;
}

// ───────── Segmented (radiogroup, ←/→) ─────────
export function segmented(items: { id: string; label: string; title?: string; disabled?: boolean }[], value: string, onPick: (id: string) => void,
  opts: { sans?: boolean; small?: boolean; label?: string } = {}): HTMLElement {
  const g = el("div", { className: `seg${opts.sans ? " sans" : ""}${opts.small ? " s" : ""}`, role: "radiogroup", "aria-label": opts.label ?? "" });
  const bs = items.map((it) => el("button", { type: "button", role: "radio", textContent: it.label, title: it.title, disabled: it.disabled,
    "aria-checked": String(it.id === value), tabIndex: it.id === value ? 0 : -1, onclick: () => onPick(it.id) }));
  g.addEventListener("keydown", (e) => {
    const i = bs.findIndex((b) => b === document.activeElement);
    const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!d || i < 0) return;
    e.preventDefault();
    const j = (i + d + bs.length) % bs.length;
    bs[j].focus();
    onPick(items[j].id);
  });
  g.append(...bs);
  return g;
}

export function field(label: string, control: Node, cls = "", right?: Node): HTMLElement {
  return el("div", { className: `field ${cls}` }, el("div", { className: "field-head" }, el("span", { className: "field-label", textContent: label }), right ?? null), control);
}

// ───────── ContextSlider: log2 scale from 4K to the model's max_context (up to 16M), steps by powers of two ─────────
export function ctxSlider(value: number, max: number, onPick: (n: number) => void): HTMLElement {
  const hi = Math.max(12, Math.min(24, Math.floor(Math.log2(max || 262144))));
  const r = el("input", { type: "range", min: "12", max: String(hi), step: "1", value: String(Math.min(hi, Math.max(12, Math.round(Math.log2(value))))),
    "aria-label": "Context", "aria-valuetext": `${ctxLabel(value)} token` });
  const fill = () => r.style.setProperty("--fill", `${((Number(r.value) - 12) / Math.max(1, hi - 12)) * 100}%`);
  fill();
  r.oninput = fill;
  r.onchange = () => onPick(2 ** Number(r.value));
  const ticks = el("div", { className: "ticks" }, ...[12, 14, 16, 18, 20, 22, 24].filter((k) => k <= hi).map((k) => el("span", { textContent: ctxLabel(2 ** k) })));
  return el("div", { className: "ctx-slider" }, r, ticks);
}

export function selectBox(opts: { id: string; label: string }[], value: string, onPick: (v: string) => void, aria: string, disabled = false, title?: string): HTMLElement {
  const s = el("select", { "aria-label": aria, disabled, title, onchange: () => onPick(s.value) },
    ...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  return el("div", { className: "select" }, s, icon("chevron-down", 14));
}

// ───────── Popover / bottom sheet ─────────
let openPop: { close: () => void } | null = null;
export function closePop() { openPop?.close(); }
export function popover(anchor: HTMLElement, content: HTMLElement, opts: { title?: string; sub?: string; onClose?: () => void } = {}) {
  closePop();
  const wrap = anchor.parentElement!;
  const scrim = el("div", { className: "scrim m-only" });
  const pop = el("div", { className: "pop" }, content);
  const close = () => {
    pop.remove(); scrim.remove(); anchor.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", outside, true); document.removeEventListener("keydown", esc, true);
    if (openPop?.close === close) openPop = null;
    opts.onClose?.();
  };
  const outside = (e: Event) => { if (!pop.contains(e.target as Node) && !anchor.contains(e.target as Node)) close(); };
  const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); close(); anchor.focus(); } };
  wrap.append(pop);
  document.body.append(scrim);
  if (pop.getBoundingClientRect().right > innerWidth - 8) pop.classList.add("right");
  anchor.setAttribute("aria-expanded", "true");
  setTimeout(() => { document.addEventListener("pointerdown", outside, true); document.addEventListener("keydown", esc, true); });
  openPop = { close };
  return close;
}

// Picker (combobox + listbox): search, optional tabs, groups, meta and a trailing badge per option.
export interface PickItem { id: string; main: string; meta?: string; group: string; logo?: string | null; ic?: string; badge?: () => Node | null; keywords?: string }
export interface PickerOpts {
  label: string; items: PickItem[]; value: string; mono?: boolean; onPick: (id: string) => void; placeholder: string;
  tabs?: { id: string; label: string; test: (it: PickItem) => boolean }[]; sheetTitle?: string; sheetSub?: () => string; cls?: string;
  pinned?: { label: string; ids: string[] };
}
let pickN = 0;
export function picker(o: PickerOpts): HTMLElement {
  const cur = o.items.find((i) => i.id === o.value) ?? o.items[0];
  const lid = `pick-${++pickN}`;
  const b = el("button", { type: "button", className: "picker", "aria-haspopup": "listbox", "aria-expanded": "false", "aria-label": `${o.label}: ${cur?.main}` },
    el("span", { className: "picker-logo", "aria-hidden": "true" }, cur?.ic ? icon(cur.ic) : cur?.logo ?? ""),
    el("span", { className: "picker-text" }, el("span", { className: `picker-main${o.mono ? " mono" : ""}`, textContent: cur?.main ?? "" }),
      el("span", { className: "picker-meta", textContent: cur?.meta ?? "" })),
    el("span", { className: "chev" }, icon("chevron-down")));
  b.onclick = () => {
    if (b.getAttribute("aria-expanded") === "true") return closePop();
    const input = el("input", { type: "search", placeholder: o.placeholder, role: "combobox", "aria-controls": lid, "aria-expanded": "true", "aria-autocomplete": "list", autocomplete: "off" });
    const list = el("div", { className: "pop-list", id: lid, role: "listbox", "aria-label": o.label });
    let tab = o.tabs?.[0]?.id ?? "", active = 0, shown: PickItem[] = [];
    const tabs = o.tabs ? el("div", { className: "pop-tabs", role: "tablist" }) : null;
    const draw = () => {
      const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
      const t = o.tabs?.find((x) => x.id === tab);
      shown = o.items.filter((it) => (!t || t.test(it)) && words.every((w) => `${it.main} ${it.meta} ${it.group} ${it.keywords ?? ""}`.toLowerCase().includes(w)));
      if (tabs) tabs.replaceChildren(...o.tabs!.map((x) => el("button", { type: "button", role: "tab", "aria-selected": String(x.id === tab),
        textContent: `${x.label} ${o.items.filter(x.test).length}`, onclick: () => { tab = x.id; active = 0; draw(); } })));
      const groups = new Map<string, PickItem[]>();
      if (o.pinned && !words.length) {
        const p = shown.filter((it) => o.pinned!.ids.includes(it.id)).sort((a, z) => o.pinned!.ids.indexOf(a.id) - o.pinned!.ids.indexOf(z.id));
        if (p.length) groups.set(o.pinned.label, p);
      }
      for (const it of shown) if (!(o.pinned && !words.length && o.pinned.ids.includes(it.id))) groups.set(it.group, [...(groups.get(it.group) ?? []), it]);
      shown = [...groups.values()].flat();
      active = Math.min(active, Math.max(0, shown.length - 1));
      let n = 0;
      list.replaceChildren(...(shown.length ? [...groups].flatMap(([g, its]) => [el("div", { className: "pop-group field-label", textContent: g }),
        ...its.map((it) => {
          const k = n++;
          const opt = el("button", { type: "button", role: "option", id: `${lid}-${k}`, className: `opt${k === active ? " active" : ""}`, tabIndex: -1,
            "aria-selected": String(it.id === o.value), onclick: () => { closePop(); if (it.id !== o.value) o.onPick(it.id); b.focus(); } },
            el("span", { className: "picker-logo", "aria-hidden": "true" }, it.ic ? icon(it.ic) : it.logo ?? ""),
            el("span", { className: "picker-text" }, el("span", { className: `picker-main${o.mono ? " mono" : ""}`, textContent: it.main }),
              el("span", { className: "picker-meta", textContent: it.meta ?? "" })),
            it.badge?.() ?? null, it.id === o.value ? icon("check", 16) : null);
          opt.querySelector("svg.i:last-child")?.classList.add("opt-check");
          return opt;
        })]) : [el("div", { className: "pop-empty", textContent: `Không tìm thấy “${input.value}”. Thử tên ngắn hơn, ví dụ “4090” hoặc “qwen 35b”.` })]));
      input.setAttribute("aria-activedescendant", shown.length ? `${lid}-${active}` : "");
    };
    input.oninput = () => { active = 0; draw(); };
    input.onkeydown = (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + shown.length) % Math.max(1, shown.length);
        draw();
        document.getElementById(`${lid}-${active}`)?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter" && shown[active]) { e.preventDefault(); closePop(); if (shown[active].id !== o.value) o.onPick(shown[active].id); b.focus(); }
    };
    const head = el("div", { className: "pop-head" },
      el("div", { className: "sheet-title" }, el("div", {}, el("div", { className: "t-h3", textContent: o.sheetTitle ?? o.label }),
        o.sheetSub ? el("div", { className: "t-small c-secondary", textContent: o.sheetSub() }) : null), btn(null, { ic: "x", title: "Đóng", onclick: closePop })),
      el("div", { className: "pop-search" }, icon("search"), input), tabs);
    popover(b, el("div", { style: "display:contents" }, head, list));
    draw();
    const i = shown.findIndex((x) => x.id === o.value);
    if (i >= 0) { active = i; draw(); document.getElementById(`${lid}-${i}`)?.scrollIntoView({ block: "center" }); }
    input.focus({ preventScroll: true });
  };
  return el("div", { className: `field ${o.cls ?? ""}` }, el("span", { className: "field-label", textContent: o.label }), b);
}

// Model and hardware pickers with the design's meta lines. Hardware options carry the verdict of the current config when one is given.
export function modelItems(d: UiData, models = d.models, verdict?: (id: string) => Verdict | null): PickItem[] {
  return models.map((m) => ({ id: m.id, main: modelName(m.id), meta: modelMeta(m) + (m.status === "provisional" ? ` · ${UNVERIFIED}` : "") + (m.warning ? " · ⚠ có cảnh báo" : ""),
    group: familyOf(m.id), logo: modelLogo(m.id), keywords: m.id,
    badge: verdict ? () => { const v = verdict(m.id); return v ? badge(v) : null; } : undefined }));
}
export function hwItems(d: UiData, verdict?: (id: string) => Verdict | null): PickItem[] {
  return [...d.hardware].sort(byGeneration).map((h) => ({ id: h.id, main: shortHw(h), meta: hwMeta(h) + (h.status === "provisional" ? ` · ${UNVERIFIED}` : ""),
    group: hwGroup(h.id), ic: "microchip", keywords: `${h.name} ${h.vendor ?? ""}`,
    badge: verdict ? () => { const v = verdict(h.id); return v ? badge(v) : null; } : undefined }));
}
export const HW_TABS = [
  { id: "all", label: "Tất cả", test: () => true },
  { id: "nvidia", label: "NVIDIA", test: (it: PickItem) => it.group.startsWith("NVIDIA") },
  { id: "amd", label: "AMD", test: (it: PickItem) => it.group.startsWith("AMD") },
  { id: "apple", label: "Apple", test: (it: PickItem) => it.group.startsWith("Apple") },
];

// ───────── Inspector content ("receipt"): formula → inputs → sources → warnings ─────────
export const sourceLabel = (i: Detail["inputs"][number]) => {
  const s = i.sources?.[0];
  if (s) {
    const u = s.url.toLowerCase();
    return u.includes("config.json") ? "config.json" : u.includes("huggingface.co") ? "Hugging Face" : u.includes("github.com/ggml-org/llama.cpp") ? "llama.cpp"
      : u.includes("github.com/vllm") ? "vLLM" : (() => { try { return new URL(s.url).hostname.replace(/^www\./, ""); } catch { return "nguồn"; } })();
  }
  return i.status === "provisional" ? UNVERIFIED : /context|sequences|kv_dtype|bạn/.test(i.name) ? "bạn chọn" : i.name === "relErr" ? "mặc định" : "";
};
export function inspectorBody(details: Detail[], head?: { label: string; value: string; unit?: string; sub?: string; extra?: Node }): Node[] {
  const out: Node[] = [];
  if (head) out.push(el("div", { className: "insp-sec" }, el("span", { className: "field-label", textContent: head.label }),
    el("div", { className: "insp-big" }, head.value, head.unit ? el("small", { textContent: head.unit }) : null),
    head.sub ? el("div", { className: "t-mono-s c-tertiary", textContent: head.sub }) : null, head.extra ?? null));
  for (const d of details) {
    const lines = d.formula.split(/;\s+/);
    const sec = el("div", { className: "insp-sec" });
    if (details.length > 1 || !head) sec.append(el("div", { className: "t-h4", textContent: d.title }));
    sec.append(el("span", { className: "field-label", textContent: "Công thức" }),
      el("div", { className: "code" }, ...lines.map((l, k) => el("div", { className: k ? "" : "k", textContent: l }))));
    if (d.inputs.length) {
      sec.append(el("span", { className: "field-label", textContent: "Đầu vào", style: "margin-top:8px" }),
        el("div", { className: "kv-table" }, ...d.inputs.map((i) => el("div", { className: "kv-row" },
          el("span", { className: "n", textContent: i.name }), el("span", { className: "v", textContent: i.value }),
          el("span", { className: `s${i.status === "provisional" ? " unv" : ""}`, textContent: sourceLabel(i) }),
          i.note ? el("span", { className: "note", textContent: i.note }) : null))));
    }
    const seen = new Set<string>();
    const srcs = d.inputs.flatMap((i) => i.sources ?? []).filter((s) => !seen.has(s.url) && seen.add(s.url));
    if (srcs.length) sec.append(el("span", { className: "field-label", textContent: "Nguồn", style: "margin-top:8px" }),
      ...srcs.slice(0, 8).map((s) => el("div", { className: "insp-src" }, icon("external-link", 14),
        el("span", {}, el("a", { href: s.url, target: "_blank", rel: "noopener", textContent: s.title ?? s.url.replace(/^https?:\/\//, "") }), " ",
          el("small", { textContent: `lấy ngày ${s.retrieved_at}` })))),
      srcs.length > 8 ? el("div", { className: "insp-note", textContent: `+ ${srcs.length - 8} nguồn khác trong bảng đầu vào` }) : "");
    const unv = d.inputs.filter((i) => i.status === "provisional").map((i) => i.name);
    if (unv.length) sec.append(el("div", { className: "alert" }, icon("triangle-alert"), el("span", { textContent: `${unv.join(", ")}: ${UNVERIFIED} (chưa có số đo thật hoặc chưa qua kiểm chứng).` })));
    if (d.note) sec.append(el("div", { className: "alert info" }, icon("info"), el("span", { textContent: d.note })));
    out.push(sec);
  }
  return out;
}

// Model-level warning still under review, shown on every view.
export function modelWarning(d: UiData, modelId: string): HTMLElement | null {
  const w = d.models.find((m) => m.id === modelId)?.warning;
  return w ? el("div", { className: "alert", role: "alert" }, icon("triangle-alert"), el("span", { textContent: `Cảnh báo dữ liệu: ${w}` })) : null;
}
export const errorCard = (msg: string, retry?: () => void) => el("div", { className: "alert error", role: "alert" }, icon("triangle-alert"),
  el("span", { className: "grow", textContent: msg }), retry ? btn("Thử lại", { kind: "s", onclick: retry }) : null);

// Redraw a chart when its box changes width (sidebar rail, inspector opening, window resize).
export function onWidth(box: HTMLElement, draw: (w: number) => void) {
  let last = 0;
  new ResizeObserver(() => { const w = Math.round(box.clientWidth); if (w && w !== last) { last = w; draw(w); } }).observe(box);
}
