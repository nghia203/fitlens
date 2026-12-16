// View 2 "Context tối đa" (design: App · Context tối đa). Crossings: buildCurve in the worker; chart points: fitMemory sampled on a log2 axis.
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, parseSwa, parseNku, clampContext, buildView, fitInput, fmt, type Config, type UiData, type View } from "./fitbar.ts";
import { TITLE, type CurveResult } from "./curve.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, ctxLabel, DEFAULTS, el, errorCard, gbNum, icon, inspectorBody, makeAsk, modelWarning, num1, onWidth, pickId, posInt,
  provisionalBadge, quickFit, rangeGB, shortHw, statCard, svg, vcls, verdictIcon,
} from "./kit.ts";
import type { Part } from "./theme.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./worker.js");
  const content = $("content");
  let disposed = false; // a request that is still in flight when the view is left must not touch the URL
  onDispose(() => { disposed = true; });
  const { kvDtypes } = await ask<{ kvDtypes: KvDtype[] }>();

  const q = new URLSearchParams(location.search);
  const cfg: Config = {
    model: pickId(q, "model", data.models.map((m) => m.id), DEFAULTS.model),
    hw: pickId(q, "hw", data.hardware.map((h) => h.id), DEFAULTS.hw),
    quant: pickId(q, "quant", data.quants.map((x) => x.id), DEFAULTS.quant),
    kv: pickId(q, "kv", ["f16", ...kvDtypes], "f16") as KvDtype,
    ctx: posInt(q, "ctx", DEFAULTS.ctx), seq: posInt(q, "seq", 1), ub: parseUb(q), swa: parseSwa(q), nku: parseNku(q),
  };
  let last: { c: CurveResult; v: View; modelMax: number } | null = null;
  let ctxNote = "";
  document.title = `FitLens — ${TITLE}`;
  $("actions").append(btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));

  app.config({
    cfg, fields: ["model", "hw", "quant", "ctx", "kv"], kvs: kvDtypes, verdicts: true, onChange: update,
    advanced: () => [
      { label: "Số sequence", value: String(cfg.seq), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", value: String(cfg.ub), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, value: cfg.swa ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, value: cfg.nku ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.nku = v === "1"; } },
    ],
  });
  app.onUnit(() => { syncUrl(); if (last) render(); });

  function syncUrl() {
    if (disposed) return;
    history.replaceState(null, "", `?${new URLSearchParams({ model: cfg.model, hw: cfg.hw, quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0", unit: app.unit })}`);
  }

  async function update() {
    ctxNote = clampContext(data, cfg);
    app.refresh();
    syncUrl();
    try {
      const modelMax = data.models.find((x) => x.id === cfg.model)!.fields.max_context?.value as number | undefined;
      if (!modelMax) throw new Error("hồ sơ model chưa có max_context");
      const { curve } = await ask<{ curve: CurveResult }>({ curve: { input: fitInput(data, cfg), modelMax } });
      last = { c: curve, v: buildView(data, cfg, curve.at, app.unit), modelMax };
      render();
    } catch (e) {
      last = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  const hw = () => data.hardware.find((h) => h.id === cfg.hw)!;
  const ctxText = (n: number | null) => (n == null ? "—" : ctxLabel(n));

  function render() {
    const { c, v, modelMax } = last!, unit = app.unit, { max } = c;
    const kv1k = quickFit(data, { ...cfg, ctx: 1024 }), kv2k = quickFit(data, { ...cfg, ctx: 2048 });
    const per1k = kv1k && kv2k ? kv2k.kv.typical - kv1k.kv.typical : null;
    const sure = max.capped ? modelMax : max.high;
    const stats = el("div", { className: "grid-4" },
      statCard("Chắc chắn vừa", null, sure == null ? "Không" : ctxText(sure), max.capped ? "cả context tối đa của model" : "cận trên dải sai số vẫn vừa", { dot: "fits", color: "fits", onclick: () => show("free") }),
      statCard("Điển hình", null, ctxText(max.capped ? modelMax : max.typical), "giá trị điển hình chạm dung lượng", { dot: "tight", color: "tight", onclick: () => show("free") }),
      statCard("Lạc quan", null, ctxText(max.capped ? modelMax : max.low), "cận dưới dải sai số", { dot: "nofit", onclick: () => show("free") }),
      statCard("KV mỗi 1K token", "memory-stick", per1k == null ? "—" : `${(gbNum(per1k, unit) * 1000).toFixed(0)} M${unit === "GB" ? "B" : "iB"}`, `${cfg.kv} · tăng tuyến tính`, { onclick: () => show("kv") }));

    const box = el("div", { className: "chart" });
    const head = el("div", { className: "chart-head" },
      el("span", { className: "legend" }, ...([["weights", "Trọng số"], ["kv", "KV cache"], ...(c.points.some((p) => p.recurrent > 0) ? [["recurrent", "Trạng thái hồi quy"]] : []), ["band", "Dải sai số"]] as [string, string][])
        .map(([p, l]) => el("button", { type: "button", onclick: () => p !== "band" && show(p as Part) }, el("i", { className: `sw sw-${p}`, "aria-hidden": "true" }), l))),
      el("span", { className: "end", textContent: "Trục ngang: context theo thang log₂ · bấm vùng để xem công thức" }));
    const card = el("section", { className: "card pad", style: "gap:16px" },
      el("div", { className: "verdict-row" }, verdictIcon(v.verdict),
        el("div", { className: "grow" }, el("div", { className: `verdict-title ${vcls(v.verdict)}`, style: "font-size:18px" }, headline(), v.unverified ? provisionalBadge() : null),
          el("p", { className: "verdict-text", textContent: `Ở ${ctxLabel(cfg.ctx)} cần ${fmt(c.at.used.typical, unit)} (dải ${rangeGB(c.at.used, unit)}) trên ${fmt(c.at.capacityBytes, unit)} của ${shortHw(hw())}.${ctxNote}` }))),
      head, box);
    onWidth(box, (w) => draw(box, w));

    const steps = [4096, 8192, 32768, 131072, 262144, 1048576].filter((n) => n <= modelMax).slice(-5); // 5 cards: 1M models drop 4K
    const cards = el("div", { className: `grid-${Math.min(5, Math.max(3, steps.length))}` }, ...steps.map((n) => {
      const r = quickFit(data, { ...cfg, ctx: n });
      return el("button", { type: "button", className: `card stat${n === cfg.ctx ? " sel" : ""}`, onclick: () => { cfg.ctx = n; update(); }, title: `Đặt context ${ctxLabel(n)}` },
        el("div", { className: "row", style: "justify-content:space-between" }, el("span", { className: "t-h3", textContent: ctxLabel(n) }), r ? badge(r.verdict) : null),
        el("div", { className: "stat-sub mono", textContent: r ? `${num1(r.used.typical, unit)} ${unit} · dải ${num1(r.used.low, unit)}–${num1(r.used.high, unit)}` : "—" }));
    }));
    content.replaceChildren(...[modelWarning(data, cfg.model), stats, card,
      el("div", { className: "section-head" }, icon("ruler"), el("h2", { className: "t-h3", textContent: "Ở các mức context thường dùng" }), el("span", { className: "end", textContent: "Bấm để đặt context" })),
      cards].filter(Boolean) as Node[]);
  }

  function headline(): string {
    const { max, modelMax } = { ...last!.c, modelMax: last!.modelMax };
    if (max.low == null) return "Không vừa, kể cả 1 token context";
    if (max.capped) return `Vừa cả ${ctxLabel(modelMax)} context của model`;
    if (max.high == null) return `Chỉ vừa nếu lạc quan: tối đa ${ctxLabel(max.low)}`;
    return `Chắc chắn vừa tới ${ctxLabel(max.high)} · điển hình ${ctxLabel(max.typical!)}`;
  }

  // Stacked areas on a log2 context axis, sampled with fitMemory (weights flat, KV growing), plus the error band and capacity line.
  function draw(box: HTMLElement, W: number) {
    const { c, modelMax } = last!, unit = app.unit, cap = c.at.capacityBytes;
    const H = 360, L = 56, R = 16, T = 24, B = 32;
    const x0 = 10, x1 = Math.max(12, Math.ceil(Math.log2(modelMax)));
    const pts: { ctx: number; w: number; r: number; kv: number; lo: number; hi: number }[] = [];
    for (let k = 0; k <= 96; k++) {
      const ctx = Math.round(2 ** (x0 + ((x1 - x0) * k) / 96));
      const f = quickFit(data, { ...cfg, ctx });
      if (f) pts.push({ ctx, w: f.weights.typical, r: f.recurrent?.typical ?? 0, kv: f.kv.typical, lo: f.used.low, hi: f.used.high });
    }
    if (!pts.length) return;
    const g = unit === "GB" ? 1e9 : 2 ** 30;
    const top = Math.max(cap, ...pts.map((p) => Math.min(p.hi, cap * 1.6)));
    const step = [4, 8, 16, 32, 64, 128].find((s) => (top / g) / s <= 6) ?? 256;
    const yMax = Math.ceil((top / g) * 1.05 / step) * step * g;
    const x = (n: number) => L + ((Math.log2(n) - x0) / (x1 - x0)) * (W - L - R);
    const y = (b: number) => H - B - (Math.min(b, yMax) / yMax) * (H - T - B);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": `Bộ nhớ theo context, dung lượng ${fmt(cap, unit)}` });
    for (let v = 0; v <= yMax / g + 1e-9; v += step)
      s.append(svg("line", { x1: L, x2: W - R, y1: y(v * g), y2: y(v * g), class: "grid" }), svg("text", { x: L - 8, y: y(v * g) + 4, "text-anchor": "end" }, `${v}`));
    s.append(svg("text", { x: L - 8, y: T - 10, "text-anchor": "end" }, unit));
    for (let e = x0; e <= x1; e++) if ((e - x0) % (W < 600 ? 2 : 1) === 0) s.append(svg("text", { x: x(2 ** e), y: H - B + 18, "text-anchor": "middle" }, ctxLabel(2 ** e)));
    const area = (hi: (p: (typeof pts)[0]) => number, lo: (p: (typeof pts)[0]) => number) =>
      pts.map((p) => `${x(p.ctx).toFixed(1)},${y(hi(p)).toFixed(1)}`).concat([...pts].reverse().map((p) => `${x(p.ctx).toFixed(1)},${y(lo(p)).toFixed(1)}`)).join(" ");
    const part = (p: Part, label: string, pointsAttr: string, opacity = 1) => {
      const e = svg("polygon", { points: pointsAttr, fill: `var(--data-${p})`, "fill-opacity": opacity, role: "button", tabindex: 0, "aria-label": label });
      e.append(svg("title", {}, label));
      e.addEventListener("click", () => show(p));
      e.addEventListener("keydown", (ev) => { if ((ev as KeyboardEvent).key === "Enter") show(p); });
      return e;
    };
    s.append(svg("polygon", { points: area((p) => p.hi, (p) => p.lo), fill: "var(--data-band)", "fill-opacity": 0.14, "pointer-events": "none" }));
    s.append(part("weights", "Trọng số", area((p) => p.w, () => 0), 0.85));
    if (pts.some((p) => p.r > 0)) s.append(part("recurrent", "Trạng thái hồi quy", area((p) => p.w + p.r, (p) => p.w), 0.85));
    s.append(part("kv", "KV cache", area((p) => p.w + p.r + p.kv, (p) => p.w + p.r), 0.85));
    const w0 = pts[0].w;
    if (y(0) - y(w0) > 30 && W - L - R > 360) s.append(svg("text", { x: L + 16, y: y(w0 / 2) + 5, class: "on-weights" }, `Trọng số ${num1(w0, unit)} ${unit} — không đổi theo context`));
    // Capacity line.
    const capLine = svg("line", { x1: L, x2: W - R, y1: y(cap), y2: y(cap), stroke: "var(--text-primary)", "stroke-width": 1.5, "stroke-dasharray": "6 4", role: "button", tabindex: 0, "aria-label": "Dung lượng" });
    capLine.addEventListener("click", () => show("free"));
    s.append(capLine, svg("text", { x: W - R, y: y(cap) - 8, "text-anchor": "end", class: "lbl" }, `Dung lượng ${num1(cap, unit)} ${unit} · ${shortHw(hw())}`));
    // Crossings.
    const { max } = c;
    if (!max.capped) for (const [n, color, label, dy] of [[max.high, "fits", "chắc chắn", 0], [max.typical, "tight", "điển hình", 16]] as const) {
      if (n == null || n < 2 ** x0 || n > 2 ** x1) continue;
      s.append(svg("line", { x1: x(n), x2: x(n), y1: T, y2: H - B, stroke: `var(--status-${color})`, "stroke-dasharray": "3 3", "pointer-events": "none" }),
        svg("text", { x: x(n) + 6, y: T + 4 + dy, style: `fill:var(--status-${color})` }, `${label} ≤ ${ctxLabel(n)}`));
    }
    // Current context.
    const cur = quickFit(data, cfg);
    if (cur && cfg.ctx >= 2 ** x0 && cfg.ctx <= 2 ** x1) {
      const cx = x(cfg.ctx), cy = y(cur.used.typical);
      s.append(svg("circle", { cx, cy, r: 5, fill: "var(--bg-canvas)", stroke: "var(--text-primary)", "stroke-width": 2 }),
        svg("text", { x: cx + (cx > W - 160 ? -10 : 10), y: cy - 10, "text-anchor": cx > W - 160 ? "end" : "start", class: "lbl" }, `${ctxLabel(cfg.ctx)} · ${num1(cur.used.typical, unit)} ${unit}`));
    }
    box.replaceChildren(s);
  }

  function show(part: Part) {
    if (!last) return;
    const d = last.v.details[part], r = last.c.at, unit = app.unit;
    const range = part === "weights" ? r.weights : part === "kv" ? r.kv : part === "recurrent" ? r.recurrent : r.free;
    app.inspect({ title: d.title, body: inspectorBody([d], range ? { label: `${d.title} @ ${ctxLabel(cfg.ctx)}`, value: num1(range.typical, unit), unit, sub: `dải ${rangeGB(range, unit)}` } : undefined) });
  }

  update();
}
