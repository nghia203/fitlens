// Landing page (design: Landing · Desktop / Mobile). Every number is the engine's: the live product window, hardware tiles and the receipt
// all run fitMemory on the main thread (one call each) through buildView.
import { buildView, fmt, type Config, type UiData } from "./fitbar.ts";
import { parseAsk } from "./ask.ts";
import { PAGES } from "./nav.ts";
import { GITHUB, METHOD, hrefFor, stored } from "./shell.ts";
import {
  badge, ctxLabel, DEFAULTS, el, FEATURED, fitBar, HW_TABS, hwItems, icon, loadData, modelItems, num1, picker, quickFit, rangeGB, segmented, shortHw, sourceLabel, svg, swatch,
  vcls, verdictIcon,
} from "./kit.ts";

const $ = (id: string) => document.getElementById(id)!;
for (const s of document.querySelectorAll<HTMLElement>("[data-ic]")) { const i = icon(s.dataset.ic!); i.classList.add(...s.classList); s.replaceWith(i); }
for (const id of ["nav-gh", "cta-gh"]) ($(id) as HTMLAnchorElement).href = GITHUB;
($("nav-method") as HTMLAnchorElement).href = METHOD;

let data: UiData;
try { data = await loadData(); } catch (e) {
  $("w-result").replaceChildren(el("div", { className: "alert error", role: "alert" }, icon("triangle-alert"), `Không tải được dữ liệu: ${(e as Error).message}`));
  throw e;
}
for (const id of ["nav-open", "cta-open"]) ($(id) as HTMLAnchorElement).href = hrefFor("fit.html");

// ── ask bar: parsed on this device, then opened in the right view ──
const TRY = ["Qwen4 35B A3B · RTX 5090", "DeepSeek V4 Flash · H100", "Gemma 4 12B · M4 Max", "So sánh 3090 với 4090"];
$("try").append(...TRY.map((t) => el("button", { type: "button", className: "chip", textContent: t, onclick: () => { ($("ask-in") as HTMLInputElement).value = t; go(t); } })));
$("ask").addEventListener("submit", (e) => { e.preventDefault(); go(($("ask-in") as HTMLInputElement).value); });

function go(text: string) {
  const p = parseAsk(text, data.models, data.hardware, data.quants.map((x) => x.id), FEATURED);
  if (!p.models.length && !p.hw.length && !p.ctx) {
    $("ask-note").textContent = "Chưa nhận ra model hay phần cứng nào — thử ghi tên như “Qwen3.6 35B” hoặc “RTX 4090”.";
    return;
  }
  const s = stored();
  const pickOr = (v: string | undefined, key: string, ids: string[], d: string) => v ?? (ids.includes(s.get(key) ?? "") ? s.get(key)! : d);
  const model = pickOr(p.models[0], "model", data.models.map((m) => m.id), DEFAULTS.model);
  const hw = pickOr(p.hw[0], "hw", data.hardware.map((h) => h.id), DEFAULTS.hw);
  const quant = p.quant ?? pickOr(undefined, "quant", data.quants.map((x) => x.id), DEFAULTS.quant);
  const max = data.models.find((m) => m.id === model)?.fields.max_context?.value as number | undefined;
  const ctx = Math.min(p.ctx ?? (Number(s.get("ctx")) || DEFAULTS.ctx), max ?? Infinity);
  const q = new URLSearchParams({ model, hw, quant, ctx: String(ctx) });
  if (/so sánh|so sanh|compare|\bvs\b/i.test(text) && p.hw.length > 1) {
    for (const h of p.hw.slice(0, 3)) q.append("c", [model, h, quant, ctx].join(","));
    location.href = `compare.html?${q}`;
  } else if (p.gpus && p.gpus > 1) {
    q.set("gpus", Array(p.gpus).fill(hw).join(","));
    location.href = `gpugrid.html?${q}`;
  } else location.href = `fit.html?${q}`;
}

// ── live product window ──
const s0 = stored();
// Tool pages keep the config in sessionStorage and show a bare URL (shell.ts); the home page does the same.
if (location.search) history.replaceState(null, "", location.search);
const has = (k: string, ids: string[]) => (ids.includes(s0.get(k) ?? "") ? s0.get(k)! : null);
const cfg: Config = {
  model: has("model", data.models.map((m) => m.id)) ?? DEFAULTS.model, hw: has("hw", data.hardware.map((h) => h.id)) ?? DEFAULTS.hw,
  quant: has("quant", data.quants.map((x) => x.id)) ?? DEFAULTS.quant, kv: "f16", ctx: DEFAULTS.ctx, seq: 1,
};
const QUANTS = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"].filter((id) => data.quants.some((x) => x.id === id));
const CTX = [4096, 8192, 32768, 131072];
const fitHref = (c: Config) => `fit.html?${new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, ctx: String(c.ctx) })}`;

function drawWindow() {
  const max = data.models.find((m) => m.id === cfg.model)?.fields.max_context?.value as number | undefined;
  if (max && cfg.ctx > max) cfg.ctx = CTX.filter((n) => n <= max).at(-1) ?? max;
  const url = new URL(fitHref(cfg), location.href);
  // The address bar shows host + page only; the copy button and the tooltip keep the full link.
  $("w-url").textContent = `${url.host}${url.pathname}`;
  $("w-url").title = url.href;
  $("w-copy").onclick = () => navigator.clipboard?.writeText(url.href);
  const fit = (over: Partial<Config>) => quickFit(data, { ...cfg, ...over })?.verdict ?? null;
  $("w-controls").replaceChildren(
    picker({ label: "Model", items: modelItems(data, data.models, (id) => fit({ model: id })), value: cfg.model, mono: true, placeholder: "Tìm model…", onPick: (id) => { cfg.model = id; drawWindow(); } }),
    picker({ label: "Phần cứng", items: hwItems(data, (id) => fit({ hw: id })), value: cfg.hw, tabs: HW_TABS, placeholder: "Tìm GPU, chip…", onPick: (id) => { cfg.hw = id; drawWindow(); } }),
    el("div", { className: "field" }, el("span", { className: "field-label", textContent: "Quant trọng số" }),
      segmented(QUANTS.map((id) => ({ id, label: id })), cfg.quant, (id) => { cfg.quant = id; drawWindow(); }, { label: "Quant trọng số" })),
    el("div", { className: "field" }, el("span", { className: "field-label", textContent: "Context" }),
      el("div", { className: "row", style: "gap:8px;flex-wrap:wrap", role: "radiogroup", "aria-label": "Context" }, ...CTX.filter((n) => !max || n <= max).map((n) =>
        el("button", { type: "button", className: "chip", role: "radio", "aria-checked": String(n === cfg.ctx), textContent: ctxLabel(n), onclick: () => { cfg.ctx = n; drawWindow(); } })))));
  const r = quickFit(data, cfg);
  if (!r) { $("w-result").replaceChildren(el("div", { className: "alert error" }, icon("triangle-alert"), "Không tính được cấu hình này.")); return; }
  const v = buildView(data, cfg, r, "GB"), h = data.hardware.find((x) => x.id === cfg.hw)!, k = vcls(r.verdict);
  const TITLE: Record<string, string> = { fits: "Chạy vừa", tight: "Hơi sát, chưa chắc", nofit: "Không chạy vừa" };
  const TAIL: Record<string, string> = { fits: "Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.", tight: "Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.", nofit: "Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ." };
  const free = r.capacityBytes - r.used.typical;
  $("w-result").replaceChildren(
    el("div", { className: "verdict-row" }, verdictIcon(r.verdict, true), el("div", { className: "grow" },
      el("div", { className: `verdict-title ${k}`, textContent: TITLE[k] }),
      el("p", { className: "verdict-text" }, "Cần ", el("b", { textContent: fmt(r.used.typical, "GB") }), ` (dải ${rangeGB(r.used, "GB")}) trên `, el("b", { textContent: fmt(r.capacityBytes, "GB") }), ` của ${shortHw(h)}. ${TAIL[k]}`))),
    fitBar({ segments: v.segments.filter((s) => s.part !== "free") as never, capacity: r.capacityBytes, band: r.used, unit: "GB", capLabel: `Dung lượng ${num1(r.capacityBytes, "GB")} GB` }),
    el("div", { className: "legend", style: "margin-top:12px" },
      el("span", { className: "row", style: "gap:8px" }, swatch("weights"), "Trọng số", el("b", { textContent: fmt(r.weights.typical, "GB") }), el("span", { className: "rng", textContent: `${num1(r.weights.low, "GB")}–${num1(r.weights.high, "GB")}` })),
      el("span", { className: "row", style: "gap:8px" }, swatch("kv"), "KV cache", el("b", { textContent: fmt(r.kv.typical, "GB") }), el("span", { className: "rng", textContent: `${num1(r.kv.low, "GB")}–${num1(r.kv.high, "GB")}` })),
      el("span", { className: "row", style: "gap:8px" }, swatch("free"), free >= 0 ? "Còn trống" : "Thiếu", el("b", { textContent: fmt(Math.abs(free), "GB") })),
      el("a", { className: "end", href: fitHref(cfg) }, "Mở trong công cụ ", icon("arrow-right", 14))));
  const fb = $("w-result").querySelector<HTMLElement>(".fitbar");
  if (fb) fb.style.marginTop = "24px";
}
drawWindow();

const ORDER = ["fit.html", "curve.html", "layers.html", "gpugrid.html", "matrix.html", "serve.html", "roofline.html", "compare.html"];
// ── stats: counts from data.json; the error is the engine's weights error (p90 of the verified golden cases) ──
const rel = data.relErr.value, errPct = Math.round((typeof rel === "number" ? rel : rel.weights) * 100);
$("stats").append(...([[String(data.models.length), "model có hồ sơ, mỗi trường kèm nguồn"], [String(data.hardware.length), "phần cứng: GPU rời, Apple Silicon, card trung tâm dữ liệu"],
  [`±${errPct}%`, "sai số trọng số, phân vị 90 so với ca kiểm thử thật"], [String(ORDER.length), "góc nhìn cho cùng một cấu hình — đổi view không mất lựa chọn"]] as const)
  .map(([n, t]) => el("div", { className: "lp-stat" }, el("span", { className: "lp-stat-n", textContent: n }), el("span", { className: "t-small c-secondary", textContent: t }))));

// ── bento: the eight views with small pictures (illustrations, not data) ──
const ABOUT: Record<string, string> = {
  "fit.html": "VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và có vừa không.",
  "curve.html": "Context dài nhất chạy được trước khi hết bộ nhớ.",
  "layers.html": "Từng layer giữ bao nhiêu KV cache hoặc trạng thái.",
  "gpugrid.html": "Chia model qua nhiều GPU hoặc offload sang RAM.",
  "matrix.html": "So các mức quant trên cùng một phần cứng.",
  "serve.html": "Số người dùng phục vụ đồng thời với vLLM.",
  "roofline.html": "Tốc độ decode ước lượng và nút thắt.",
  "compare.html": "Đặt nhiều cấu hình cạnh nhau.",
};
const SPAN: Record<string, number> = { "fit.html": 2, "matrix.html": 2, "roofline.html": 2, "compare.html": 2 };
$("bento").append(...ORDER.map((f) => {
  const p = PAGES.find((x) => x[0] === f)!;
  return el("a", { className: `card lp-q${SPAN[f] ? " wide" : ""}`, href: hrefFor(f) },
    el("div", { className: "lp-thumb", "aria-hidden": "true" }, thumb(f, SPAN[f] ? 480 : 220, 86)),
    el("div", { className: "row", style: "gap:8px;align-items:flex-start" }, el("span", { className: "t-h4 grow", textContent: p[1] }), icon("arrow-up-right")),
    el("span", { className: "t-small c-secondary", textContent: ABOUT[f] }));
}));

function thumb(kind: string, w: number, h: number): SVGElement {
  const s = svg("svg", { viewBox: `0 0 ${w} ${h}`, width: "100%", height: h, preserveAspectRatio: "xMidYMid meet" });
  const r = (a: Record<string, string | number>) => s.append(svg("rect", a));
  const V = (n: string) => `var(--${n})`;
  if (kind === "fit.html") {
    r({ x: 0, y: h / 2 - 14, width: w, height: 28, rx: 7, fill: V("data-free"), stroke: V("border-default") });
    r({ x: 0, y: h / 2 - 14, width: w * 0.56, height: 28, rx: 7, fill: V("data-weights") });
    r({ x: w * 0.55, y: h / 2 - 14, width: w * 0.14, height: 28, fill: V("data-kv") });
    r({ x: w * 0.78, y: h / 2 - 24, width: 2, height: 48, fill: V("data-capacity") });
  } else if (kind === "curve.html") {
    const pts = Array.from({ length: 21 }, (_, i) => { const x = (i / 20) * w; return `${x.toFixed(0)},${(h - 18 - (x / w) ** 3 * (h - 24)).toFixed(0)}`; }).join(" ");
    s.append(svg("line", { x1: 0, x2: w, y1: 26, y2: 26, stroke: V("text-tertiary"), "stroke-width": 1.5 }), svg("polyline", { points: pts, fill: "none", stroke: V("data-kv"), "stroke-width": 2.5 }),
      svg("circle", { cx: w * 0.83, cy: 26, r: 4.5, fill: V("data-capacity") }));
  } else if (kind === "layers.html") {
    for (let i = 0; i < 20; i++) { const tall = i % 6 === 5, bh = tall ? 58 : 30; r({ x: i * (w / 20), y: h - 14 - bh, width: w / 20 - 3, height: bh, rx: 2, fill: V(tall ? "data-kv" : "data-weights") }); }
  } else if (kind === "gpugrid.html") {
    [0.8, 0.8, 0.45].forEach((f, i) => { const x = i * (w / 3) + 6, bw = w / 3 - 12;
      r({ x, y: 6, width: bw, height: h - 12, rx: 6, fill: "none", stroke: V("border-strong"), "stroke-width": 1.5 });
      r({ x: x + 5, y: h - 11 - (h - 22) * f, width: bw - 10, height: (h - 22) * f, rx: 3, fill: V("data-weights") }); });
  } else if (kind === "matrix.html") {
    const k = ["status-fits", "status-fits", "status-tight", "status-nofit"];
    for (let row = 0; row < 3; row++) for (let c = 0; c < 6; c++) { const t = k[Math.min(3, Math.floor((c + row) / 2))];
      r({ x: c * (w / 6) + 2, y: row * 28 + 2, width: w / 6 - 6, height: 24, rx: 5, fill: V(t), "fill-opacity": 0.22, stroke: V(t), "stroke-opacity": 0.6 }); }
  } else if (kind === "serve.html") {
    const cs = ["data-kv", "data-kv-2", "data-kv-3"];
    for (let i = 0; i < 60; i++) { const row = Math.floor(i / 15), c = i % 15;
      r({ x: c * (w / 15) + 1, y: row * 21 + 2, width: w / 15 - 4, height: 16, rx: 4, ...(i < 46 ? { fill: V(cs[Math.floor(i / 7) % 3]) } : { fill: "none", stroke: V("border-strong") }) }); }
  } else if (kind === "roofline.html") {
    const pts = Array.from({ length: 21 }, (_, i) => { const x = (i / 20) * w; return `${x.toFixed(0)},${(30 + (x / w) ** 2 * 40).toFixed(0)}`; }).join(" ");
    s.append(svg("line", { x1: 0, x2: w, y1: 14, y2: 36, stroke: V("text-tertiary"), "stroke-width": 1.5, "stroke-dasharray": "8 6" }), svg("polyline", { points: pts, fill: "none", stroke: V("data-weights"), "stroke-width": 2.5 }));
  } else {
    [[0.55, 0.12], [0.55, 0.12], [0.48, 0.08]].forEach(([a, b], i) => { const y = 8 + i * 26;
      r({ x: 0, y, width: w, height: 18, rx: 5, fill: V("data-free") }); r({ x: 0, y, width: w * a, height: 18, rx: 5, fill: V("data-weights") }); r({ x: w * a, y, width: w * b, height: 18, fill: V("data-kv") }); });
    r({ x: w * 0.72, y: 2, width: 2, height: h - 4, fill: V("data-capacity") });
  }
  return s;
}

// ── hardware tiles: the verdict of the window's model · quant · 32K on each featured card ──
const tileCfg: Config = { ...cfg, ctx: DEFAULTS.ctx };
const name = data.models.find((m) => m.id === tileCfg.model)!.id.split("/").pop()!;
$("hw-sub").textContent = `Kết luận tính cho ${name} · ${tileCfg.quant} · ${ctxLabel(tileCfg.ctx)}. Bấm một thẻ để thử trong công cụ.`;
($("hw-all") as HTMLAnchorElement).replaceChildren(`Xem cả ${data.hardware.length} phần cứng `, icon("arrow-right"));
($("hw-all") as HTMLAnchorElement).href = fitHref(tileCfg);
const VENDOR: Record<string, string> = { nvidia: "NVIDIA", amd: "AMD", apple: "Apple Silicon", intel: "Intel" };
$("tiles").append(...FEATURED.map((id) => data.hardware.find((x) => x.id === id)).filter((x) => !!x).map((h) => {
  const r = quickFit(data, { ...tileCfg, hw: h!.id });
  const gb = h!.fields.memory_gb.value as number, frac = h!.fields.gpu_memory_fraction_default?.value as number | undefined;
  const pct = r ? Math.round((r.used.typical / r.capacityBytes) * 100) : null;
  return el("a", { className: `card lp-tile${h!.id === cfg.hw ? " sel" : ""}`, href: fitHref({ ...tileCfg, hw: h!.id }) },
    el("div", { className: "row", style: "justify-content:space-between;gap:8px" }, el("span", { className: "t-overline c-tertiary", textContent: VENDOR[h!.vendor ?? ""] ?? h!.vendor ?? "" }), r ? badge(r.verdict) : null),
    el("span", { className: "t-h4", textContent: shortHw(h!) }),
    el("div", { className: "row", style: "gap:6px;align-items:baseline" }, el("span", { className: "lp-gb", textContent: String(gb) }),
      el("span", { className: "t-small c-tertiary", textContent: frac ? `GB · GPU dùng ${Math.round(gb * frac)} GB` : "GB" })),
    el("div", { className: "lp-meter" }, el("i", { style: `width:${Math.min(100, pct ?? 0)}%;background:var(--status-${r ? vcls(r.verdict) : "tight"})` })),
    el("div", { className: "row t-mono-s c-tertiary", style: "justify-content:space-between" }, el("span", { textContent: pct == null ? "—" : `model dùng ${pct}%` }),
      el("span", { textContent: `${h!.fields.memory_bandwidth_gbs?.value ?? "—"} GB/s` })));
}));

// ── receipt: the KV cache detail of the window's config, as the Inspector shows it ──
{
  const r = quickFit(data, tileCfg);
  if (r) {
    const d = buildView(data, tileCfg, r, "GB").details.kv;
    $("receipt").replaceChildren(
      el("div", { className: "row", style: "gap:8px" }, swatch("kv"), el("span", { className: "t-small grow", style: "font-weight:500", textContent: `KV cache · ${name}` }),
        el("span", { className: "t-mono", textContent: fmt(r.kv.typical, "GB") })),
      el("div", { className: "code" }, ...d.formula.split("; ").map((l, i) => el("span", { className: i ? "" : "k", textContent: l })),
        el("span", {}, "= ", el("b", { className: "k", textContent: fmt(r.kv.typical, "GB") }), rangeGB(r.kv, "GB").includes("–") ? ` (${rangeGB(r.kv, "GB")})` : "")),
      el("div", { className: "kv-table" }, ...d.inputs.slice(0, 5).map((i) => el("div", { className: "kv-row" },
        el("span", { className: "n", textContent: i.name }), el("span", { className: "v", textContent: i.value }), el("span", { className: "s c-accent", textContent: sourceLabel(i) })))));
  }
}

// ── footer ──
const col = (h: string, links: [string, string][]) => el("div", { className: "lp-foot-col" }, el("span", { className: "t-small", style: "font-weight:500", textContent: h }),
  ...links.map(([t, href]) => el("a", { href, textContent: t, ...(href.startsWith("http") ? { target: "_blank", rel: "noopener" } : {}) })));
$("foot-cols").append(
  col("Công cụ", [["Kiểm tra cấu hình", hrefFor("fit.html")], ["Context tối đa", hrefFor("curve.html")], ["Chọn quant", hrefFor("matrix.html")], ["So sánh", hrefFor("compare.html")]]),
  col("Dữ liệu", [[`${data.models.length} model`, `${GITHUB}/tree/main/data/models`], [`${data.hardware.length} phần cứng`, `${GITHUB}/tree/main/data/hardware`], ["Mức quant", `${GITHUB}/tree/main/data/quant`], ["Phương pháp", METHOD]]),
  col("Dự án", [["GitHub", GITHUB], ["Báo lỗi dữ liệu", `${GITHUB}/issues`]]));
