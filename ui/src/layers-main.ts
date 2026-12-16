// View 3 "Theo từng layer" (design: App · Theo từng layer). Numbers: buildLayers (engine per-layer memory) in the worker.
import type { KvDtype, Range } from "../../engine/src/memory.ts";
import { parseUb, parseSwa, parseNku, clampContext, type Config, type UiData } from "./fitbar.ts";
import { TITLE, KIND_LABEL, NO_LAYER_WEIGHTS, experts, isUnverified, layerDetails, layersInput, summary, totalDetails, type Layer, type LayersResult } from "./layers.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, btn, ctxLabel, DEFAULTS, el, errorCard, icon, inspectorBody, makeAsk, modelWarning, num1, onWidth, pickId, posInt, provisionalBadge, statCard, svg,
} from "./kit.ts";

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
  let sel: number | null = /^\d+$/.test(q.get("sel") ?? "") ? Number(q.get("sel")) : null;
  let result: LayersResult | null = null;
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
    advancedNote: "-ub quyết định cache của layer sliding.",
  });
  app.onUnit(() => { syncUrl(); if (result) render(); });

  function syncUrl() {
    if (disposed) return;
    const p = new URLSearchParams({ model: cfg.model, hw: cfg.hw, quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0", unit: app.unit });
    if (sel != null) p.set("sel", String(sel));
    history.replaceState(null, "", `?${p}`);
  }

  async function update() {
    ctxNote = clampContext(data, cfg);
    app.refresh();
    syncUrl();
    try {
      result = (await ask<{ layers: LayersResult }>({ layers: layersInput(data, cfg) })).layers;
      if (sel != null && sel >= result.layers.length) sel = null;
      render();
    } catch (e) {
      result = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  const COLOR: Record<Layer["kind"], string> = { full: "kv", sliding: "sliding", linear: "recurrent", ffn: "overhead" };
  const mem = (l: Layer): Range | null => (l.kind === "linear" ? l.recurrent : l.kv);

  function render() {
    const r = result!, unit = app.unit;
    const full = r.layers.filter((l) => l.kind === "full").reduce((a, l) => a + l.kv.typical, 0);
    const sliding = r.layers.filter((l) => l.kind === "sliding");
    const stats = el("div", { className: "grid-4" },
      statCard("Layer", "layers", String(r.layers.length), kindCount(r), { onclick: () => show("kv") }),
      statCard("KV ở layer full", "memory-stick", r.kv.typical > 0 ? `${Math.round((full / r.kv.typical) * 100)}%` : "—", `${num1(full, unit)} / ${num1(r.kv.typical, unit)} ${unit}`, { onclick: () => show("kv") }),
      statCard("KV mỗi layer sliding", "scan-search", sliding.length ? `${(num1(sliding[0].kv.typical * 1000, unit))} M${unit === "GB" ? "B" : "iB"}` : "—",
        sliding.length ? `cửa sổ ${ctxLabel(sliding[0].tokens)} token · không tăng theo context` : "model không có layer sliding", { onclick: () => sliding.length && pick(sliding[0].index) }),
      statCard("Trọng số", "box", `${num1(r.weights.typical, unit)} ${unit}`, "tổng model · chưa có số theo từng layer", { onclick: () => show("weights") }));

    const box = el("div", { className: "chart", tabIndex: 0, role: "slider", "aria-label": "Chọn layer", "aria-valuemin": "0", "aria-valuemax": String(r.layers.length - 1) });
    box.onkeydown = (e) => {
      const lastI = r.layers.length - 1, cur = sel ?? -1;
      const next = e.key === "ArrowRight" ? cur + 1 : e.key === "ArrowLeft" ? cur - 1 : e.key === "Home" ? 0 : e.key === "End" ? lastI : null;
      if (next == null) return;
      e.preventDefault();
      pick(Math.min(lastI, Math.max(0, next)));
    };
    const kinds = [...new Set(r.layers.map((l) => l.kind))];
    const card = el("section", { className: "card pad", style: "gap:16px" },
      el("div", { className: "chart-head" },
        el("span", { className: "legend" }, ...kinds.map((k) => el("span", { className: "row", style: "gap:6px" }, el("i", { className: `sw sw-${COLOR[k]}`, "aria-hidden": "true" }), KIND_LABEL[k]))),
        el("span", { className: "end" }, el("span", { className: "kbd", textContent: "←" }), " ", el("span", { className: "kbd", textContent: "→" }), " chọn layer")),
      box,
      el("p", { className: "t-small c-tertiary" }, icon("info", 14), ` ${NO_LAYER_WEIGHTS}`));
    onWidth(box, (w) => draw(box, w));

    const ex = experts(data, cfg);
    const exCard = ex ? el("button", { type: "button", className: "card pad", style: "gap:12px", onclick: () => app.inspect({ title: ex.detail.title, body: inspectorBody([ex.detail]) }) },
      el("div", { className: "section-head" }, icon("grid-3x3"), el("span", { className: "t-h3", textContent: ex.detail.title })),
      el("div", { style: "display:flex;flex-wrap:wrap;gap:3px" }, ...Array.from({ length: ex.total }, (_, k) =>
        el("i", { style: `width:10px;height:10px;border-radius:2px;${k < (ex.perToken ?? 0) ? "background:var(--data-weights)" : "border:1px solid var(--border-strong)"}` })))) : null;

    content.replaceChildren(...[modelWarning(data, cfg.model),
      el("p", { className: "t-body c-secondary" }, summary(r, unit, false) + ctxNote, " ", isUnverified(data, cfg) ? provisionalBadge() : ""),
      stats, card, exCard].filter(Boolean) as Node[]);
    if (sel != null) pick(sel, false);
  }

  function kindCount(r: LayersResult) {
    const n = new Map<string, number>();
    for (const l of r.layers) n.set(l.kind, (n.get(l.kind) ?? 0) + 1);
    return [...n].map(([k, c]) => `${c} ${k}`).join(" · ");
  }

  // One vertical bar per layer (KV or recurrent state, shared scale), lo–hi tick, kind strip below.
  function draw(box: HTMLElement, W: number) {
    const r = result!, unit = app.unit, n = r.layers.length;
    const H = 268, L = 48, R = 8, T = 26, B = 40, strip = 8;
    const top = Math.max(...r.layers.map((l) => mem(l)?.high ?? 0)) || 1;
    const slot = (W - L - R) / n, bw = Math.max(1, slot * 0.7);
    const y = (b: number) => H - B - (b / top) * (H - T - B);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": `${n} layer` });
    for (let k = 0; k <= 4; k++) {
      const v = (top * k) / 4;
      s.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }), svg("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, `${(Number(num1(v * 1000, unit))).toFixed(0)}`));
    }
    s.append(svg("text", { x: L - 6, y: T - 8, "text-anchor": "end" }, `M${unit === "GB" ? "B" : "iB"}`));
    for (const l of r.layers) {
      const x = L + l.index * slot + (slot - bw) / 2, v = mem(l);
      const g = svg("g", { role: "button", "aria-label": `Layer ${l.index}, ${KIND_LABEL[l.kind]}` });
      g.append(svg("rect", { x: L + l.index * slot, y: T, width: slot, height: H - T - B + strip + 6, fill: "transparent" }));
      if (v && v.typical > 0) {
        g.append(svg("rect", { x, y: y(v.typical), width: bw, height: y(0) - y(v.typical), rx: Math.min(2, bw / 3), fill: `var(--data-${COLOR[l.kind]})` }));
        if (bw >= 4) g.append(svg("line", { x1: x + bw / 2, x2: x + bw / 2, y1: y(v.high), y2: y(v.low), stroke: "var(--text-tertiary)", "stroke-width": 1 }));
      }
      g.append(svg("rect", { x, y: H - B + 6, width: bw, height: strip, rx: 1, fill: `var(--data-${COLOR[l.kind]})`, "fill-opacity": 0.7 }));
      if (sel === l.index) g.append(svg("rect", { x: x - 2, y: T - 4, width: bw + 4, height: H - T - B + strip + 14, rx: 3, fill: "none", stroke: "var(--accent)", "stroke-width": 2 }));
      g.addEventListener("click", () => pick(l.index));
      s.append(g);
    }
    const every = Math.max(1, Math.ceil(n / Math.floor((W - L - R) / 28)));
    for (let i = 0; i < n; i += every) s.append(svg("text", { x: L + i * slot + slot / 2, y: H - 6, "text-anchor": "middle" }, String(i)));
    box.replaceChildren(s);
  }

  function pick(i: number, redraw = true) {
    const r = result!;
    sel = i;
    syncUrl();
    const l = r.layers[i];
    const box = document.querySelector<HTMLElement>(".chart[role=slider]");
    if (box) {
      box.setAttribute("aria-valuenow", String(i));
      box.setAttribute("aria-valuetext", `Layer ${i}, ${KIND_LABEL[l.kind]}`);
      if (redraw) draw(box, Math.round(box.clientWidth));
    }
    const v = mem(l), unit = app.unit;
    app.inspect({
      title: `Layer ${i}`,
      body: inspectorBody(layerDetails(data, cfg, r, i, unit),
        v ? { label: `${KIND_LABEL[l.kind]} · ${ctxLabel(l.tokens)} token`, value: (Number(num1(v.typical * 1000, unit))).toFixed(0), unit: `M${unit === "GB" ? "B" : "iB"}`, sub: `dải ${num1(v.low * 1000, unit)} – ${num1(v.high * 1000, unit)} M${unit === "GB" ? "B" : "iB"}` } : undefined),
      onClose: () => { sel = null; syncUrl(); const b = document.querySelector<HTMLElement>(".chart[role=slider]"); if (b) draw(b, Math.round(b.clientWidth)); },
    });
  }

  function show(part: "weights" | "kv" | "recurrent") {
    const t = totalDetails(data, cfg, result!, app.unit)[part];
    app.inspect({ title: t.title, body: inspectorBody([t]) });
  }

  update();
}
