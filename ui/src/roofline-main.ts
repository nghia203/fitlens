// View 7 "Tốc độ · roofline" (design: App · Tốc độ). Numbers: buildRoofline (engine decode formulas + measured fit) in the worker;
// the "past memory" region is buildCurve's typical max context at the same config (KV f16, like the speed fits).
import { parseUb, parseSwa, parseNku, clampContext, fitInput, type UiData } from "./fitbar.ts";
import type { CurveResult } from "./curve.ts";
import { caveats, fmtTpsRange, KV_DTYPE, PART_LABEL, rooflineDetails, rooflineInput, TITLE, unverified, type DetailKey, type Roofline, type RooflineConfig, type TimePart } from "./roofline.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, btn, ctxLabel, DEFAULTS, el, errorCard, icon, inspectorBody, makeAsk, modelWarning, onWidth, pickId, posInt, provisionalBadge, shortHw, statCard, svg,
} from "./kit.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./worker.js");
  const content = $("content");
  let disposed = false; // a request that is still in flight when the view is left must not touch the URL
  onDispose(() => { disposed = true; });

  const q = new URLSearchParams(location.search);
  const cfg: RooflineConfig & { kv: string } = {
    model: pickId(q, "model", data.models.map((m) => m.id), DEFAULTS.model),
    hw: pickId(q, "hw", data.hardware.map((h) => h.id), DEFAULTS.hw),
    quant: pickId(q, "quant", data.quants.map((x) => x.id), DEFAULTS.quant),
    ctx: posInt(q, "ctx", DEFAULTS.ctx), ub: parseUb(q), swa: parseSwa(q), nku: parseNku(q), kv: KV_DTYPE,
  };
  let last: { r: Roofline; memMax: number | null } | null = null;
  let ctxNote = "";
  document.title = `FitLens — ${TITLE}`;
  $("actions").append(btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));

  app.config({
    cfg, fields: ["model", "hw", "quant", "ctx", "kv"], kvFixed: "Số đo tốc độ chạy với KV f16 (mặc định llama-bench), nên view này đọc KV là f16", verdicts: true, onChange: update,
    advanced: () => [
      { label: "-ub (n_ubatch)", value: String(cfg.ub), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, value: cfg.swa ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, value: cfg.nku ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.nku = v === "1"; } },
    ],
  });
  app.onUnit(() => { syncUrl(); if (last) render(); });

  function syncUrl() {
    if (disposed) return;
    history.replaceState(null, "", `?${new URLSearchParams({ model: cfg.model, hw: cfg.hw, quant: cfg.quant, ctx: String(cfg.ctx), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0", unit: app.unit })}`);
  }

  async function update() {
    const full = { ...cfg, kv: KV_DTYPE, seq: 1, ub: cfg.ub ?? 512 };
    ctxNote = clampContext(data, full);
    cfg.ctx = full.ctx;
    app.refresh();
    syncUrl();
    try {
      const modelMax = data.models.find((x) => x.id === cfg.model)!.fields.max_context?.value as number | undefined;
      const [{ roofline }, curve] = await Promise.all([
        ask<{ roofline: Roofline }>({ roofline: rooflineInput(data, cfg) }),
        modelMax ? ask<{ curve: CurveResult }>({ curve: { input: fitInput(data, full), modelMax } }).catch(() => null) : Promise.resolve(null),
      ]);
      const m = curve?.curve.max;
      last = { r: roofline, memMax: m && !m.capped ? m.typical ?? 0 : null };
      render();
    } catch (e) {
      last = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  const h = () => data.hardware.find((x) => x.id === cfg.hw)!;
  const tps = (x: number) => x.toFixed(x < 10 ? 1 : 0);

  function render() {
    const { r } = last!;
    const total = r.split.weights.typical + r.split.kv.typical + r.split.overhead.typical;
    const neckPct = Math.round((r.split[r.bottleneck].typical / total) * 100);
    const bw = h().fields.memory_bandwidth_gbs?.value as number;
    const stats = el("div", { className: "grid-3" },
      statCard(`Dự đoán @ ${ctxLabel(cfg.ctx)}`, "activity", r.predicted ? `${tps(r.predicted.typical)} tok/s` : "Chưa có",
        r.predicted ? `dải ${tps(r.predicted.low)} – ${tps(r.predicted.high)} tok/s` : "chưa có số đo cho phần cứng/quant này", { onclick: () => show("predicted") }),
      statCard("Trần băng thông", "gauge", `${tps(r.upper.typical)} tok/s`, `${bw} GB/s ÷ byte đọc mỗi token`, { onclick: () => show("upper") }),
      statCard("Nút thắt", "zap", PART_LABEL[r.bottleneck], `${neckPct}% thời gian mỗi token`, { onclick: () => show(r.bottleneck) }));

    const box = el("div", { className: "chart" });
    const chart = el("section", { className: "card pad", style: "gap:16px" },
      el("div", { className: "chart-head" },
        el("div", { className: "grow" }, el("div", { className: "t-h3" }, r.predicted ? `≈ ${fmtTpsRange(r.predicted)}` : `Tối đa ${fmtTpsRange(r.upper)}`,
          " ", unverified(data, cfg) ? provisionalBadge() : ""),
          el("div", { className: "t-small c-secondary", textContent: `Decode batch 1 trên ${shortHw(h())} · KV ${KV_DTYPE}${ctxNote}` })),
        el("span", { className: "legend" },
          el("button", { type: "button", onclick: () => show("predicted") }, el("i", { className: "sw sw-weights" }), "Dự đoán"),
          el("button", { type: "button", onclick: () => show("upper") }, el("i", { className: "sw sw-line" }), "Trần băng thông"),
          last!.memMax != null ? el("span", { className: "row", style: "gap:6px" }, el("i", { className: "sw", style: "background:var(--status-nofit-subtle);border:1px solid var(--status-nofit-border)" }), "Vượt bộ nhớ") : "")),
      box);
    onWidth(box, (w) => draw(box, w));

    // Time per token, stacked: weights / KV / overhead in ms.
    const parts: [TimePart, string][] = [["weights", "weights"], ["kv", "kv"], ["overhead", "overhead"]];
    const ms = (s: number) => `${(s * 1000).toFixed(s * 1000 < 10 ? 2 : 1)} ms`;
    const split = el("section", { className: "card pad", style: "gap:14px" },
      el("div", { className: "section-head" }, icon("activity"), el("h2", { className: "t-h3", textContent: `Thời gian mỗi token @ ${ctxLabel(cfg.ctx)}` }),
        el("span", { className: "end t-mono", textContent: `${ms(total)} ≈ ${tps(1 / total)} tok/s` })),
      el("div", { style: "display:flex;height:40px;border-radius:8px;overflow:hidden;gap:2px" }, ...parts.filter(([p]) => r.split[p].typical > 0).map(([p, sw]) => {
        const w = (r.split[p].typical / total) * 100;
        return el("button", { type: "button", className: `fb-seg ${sw}`, style: `position:relative;width:${w}%;height:100%`, title: `${PART_LABEL[p]}: ${ms(r.split[p].typical)}`, onclick: () => show(p), "data-inspect": "1" },
          w > 12 ? el("span", { className: "fb-seg-val", textContent: ms(r.split[p].typical) }) : "");
      })),
      el("div", { className: "legend" }, ...parts.map(([p, sw]) => el("button", { type: "button", onclick: () => show(p), "data-inspect": "1" },
        el("i", { className: `sw sw-${sw}` }), PART_LABEL[p], el("b", { textContent: ms(r.split[p].typical) })))),
      el("p", { className: "t-mono-s c-tertiary", textContent: r.predicted ? "giây/token = a × (byte trọng số + byte KV) / băng thông + b_s" : "Chưa có hệ số fit: chỉ là thời gian đọc tối thiểu (a = 1, b_s = 0)" }));

    const cav = caveats(data, cfg);
    content.replaceChildren(...[modelWarning(data, cfg.model), stats, chart, split,
      cav.length ? el("div", { className: "alert info", role: "note" }, icon("info"), el("ul", { style: "margin:0;padding-left:18px" }, ...cav.map((c) => el("li", { textContent: c })))) : null].filter(Boolean) as Node[]);
  }

  // Token/s over context on a log2 axis: predicted line with its band, dashed ceiling, red region past the memory limit.
  function draw(box: HTMLElement, W: number) {
    const { r, memMax } = last!;
    const pts = r.points.filter((p) => p.ctx >= 1024);
    if (pts.length < 2) return;
    const H = 320, L = 48, R = 16, T = 20, B = 32;
    const x0 = 10, x1 = Math.log2(r.xMax);
    const top = Math.max(...pts.map((p) => Math.max(p.upper.high, p.predicted?.high ?? 0)));
    const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500].find((s) => top / s <= 6) ?? 1000;
    const yMax = Math.ceil((top * 1.05) / step) * step;
    const x = (n: number) => L + ((Math.log2(n) - x0) / (x1 - x0)) * (W - L - R);
    const y = (v: number) => H - B - (v / yMax) * (H - T - B);
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Tốc độ decode theo context" });
    if (memMax != null && memMax < r.xMax) {
      const mx = Math.max(L, x(Math.max(1024, memMax)));
      s.append(svg("rect", { x: mx, y: T, width: W - R - mx, height: H - T - B, fill: "var(--status-nofit-subtle)" }),
        svg("line", { x1: mx, x2: mx, y1: T, y2: H - B, stroke: "var(--status-nofit-border)" }),
        svg("text", { x: Math.min(mx + 8, W - R - 150), y: T + 14, style: "fill:var(--status-nofit)" }, `vượt bộ nhớ sau ~${ctxLabel(memMax)}`));
    }
    for (let v = 0; v <= yMax; v += step) s.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }), svg("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, String(v)));
    s.append(svg("text", { x: L - 8, y: T - 8, "text-anchor": "end" }, "tok/s"));
    for (let e = x0; e <= Math.floor(x1); e++) if ((e - x0) % (W < 600 ? 2 : 1) === 0) s.append(svg("text", { x: x(2 ** e), y: H - B + 18, "text-anchor": "middle" }, ctxLabel(2 ** e)));
    const line = (f: (p: (typeof pts)[0]) => number) => pts.map((p) => `${x(p.ctx).toFixed(1)},${y(f(p)).toFixed(1)}`).join(" ");
    const ceil = svg("polyline", { points: line((p) => p.upper.typical), fill: "none", stroke: "var(--text-primary)", "stroke-width": 1.5, "stroke-dasharray": "6 4", role: "button", tabindex: 0, "aria-label": "Trần băng thông" });
    ceil.addEventListener("click", () => show("upper"));
    s.append(ceil);
    if (pts[0].predicted) {
      const band = pts.map((p) => `${x(p.ctx).toFixed(1)},${y(p.predicted!.high).toFixed(1)}`).concat([...pts].reverse().map((p) => `${x(p.ctx).toFixed(1)},${y(p.predicted!.low).toFixed(1)}`)).join(" ");
      const pl = svg("polyline", { points: line((p) => p.predicted!.typical), fill: "none", stroke: "var(--data-weights)", "stroke-width": 2.5, role: "button", tabindex: 0, "aria-label": "Tốc độ dự đoán" });
      pl.addEventListener("click", () => show("predicted"));
      s.append(svg("polygon", { points: band, fill: "var(--data-weights)", "fill-opacity": 0.15, "pointer-events": "none" }), pl);
    }
    const cur = r.predicted ?? r.upper;
    if (cfg.ctx >= 1024 && cfg.ctx <= r.xMax) {
      const cx = x(cfg.ctx), cy = y(cur.typical);
      s.append(svg("circle", { cx, cy, r: 5, fill: "var(--bg-canvas)", stroke: "var(--text-primary)", "stroke-width": 2 }),
        svg("text", { x: cx + (cx > W - 160 ? -10 : 10), y: cy - 10, "text-anchor": cx > W - 160 ? "end" : "start", class: "lbl" }, `${ctxLabel(cfg.ctx)} · ${tps(cur.typical)} tok/s`));
    }
    box.replaceChildren(s);
  }

  function show(key: DetailKey) {
    if (!last) return;
    const d = rooflineDetails(data, cfg, last.r, app.unit)[key];
    app.inspect({ title: d.title, body: inspectorBody([d]) });
  }

  update();
}
