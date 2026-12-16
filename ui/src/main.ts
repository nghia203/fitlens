// View 1 "Kiểm tra cấu hình" (design: App · Kiểm tra cấu hình / Mobile · Kiểm tra). Numbers: engine fitMemory in the worker → buildView (fitbar.ts).
import type { FitResult, Verdict } from "../../engine/src/fit.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, parseSwa, parseNku, clampContext, buildView, fitInput, fmt, TITLE, type Config, type UiData, type View } from "./fitbar.ts";
import { buildLayers, layersInput } from "./layers.ts";
import { familyOf } from "./picker.ts";
import { hrefFor, nav } from "./shell.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, ctxLabel, DEFAULTS, el, errorCard, fitBar, hwMeta, icon, inspectorBody, makeAsk, modelMeta, modelName, modelWarning, num1, pickId, posInt,
  provisionalBadge, quickFit, rangeGB, shortHw, swatch, tween, vcls, verdictIcon,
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
  let selected: Part | null = (q.get("part") as Part) || null;
  let last: { view: View; r: FitResult } | null = null;
  let ctxNote = "";
  document.title = `FitLens — ${TITLE}`;

  $("actions").append(
    btn("Thêm vào so sánh", { ic: "plus", onclick: () => { nav.go(hrefFor("compare.html")); } }),
    btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));

  app.config({
    cfg, fields: ["model", "hw", "quant", "ctx", "kv"], kvs: kvDtypes, verdicts: true, onChange: update,
    advanced: () => [
      { label: "Context (token)", value: String(cfg.ctx), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ctx = Math.floor(Number(v)); } },
      { label: "Số sequence", value: String(cfg.seq), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", value: String(cfg.ub), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, value: cfg.swa ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, value: cfg.nku ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.nku = v === "1"; } },
    ],
    advancedNote: "Số sequence: số chuỗi song song (llama.cpp -np). -ub quyết định cache của layer sliding.",
  });
  app.onUnit(() => { syncUrl(); if (last) render(); });

  function syncUrl() {
    if (disposed) return;
    const p = new URLSearchParams({ model: cfg.model, hw: cfg.hw, quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0", unit: app.unit });
    if (selected) p.set("part", selected);
    history.replaceState(null, "", `?${p}`);
  }

  async function update() {
    ctxNote = clampContext(data, cfg);
    app.refresh();
    syncUrl();
    try {
      const { result } = await ask<{ result: FitResult }>({ input: fitInput(data, cfg) });
      last = { view: buildView(data, cfg, result, app.unit), r: result };
      render();
    } catch (e) {
      last = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  const hw = () => data.hardware.find((h) => h.id === cfg.hw)!;
  const VERDICT_TITLE: Record<string, string> = { fits: "Chạy vừa", tight: "Hơi sát, chưa chắc", nofit: "Không chạy vừa" };
  const VERDICT_TAIL: Record<string, string> = {
    fits: "Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.",
    tight: "Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.",
    nofit: "Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ.",
  };

  function render() {
    const { view: v, r } = last!;
    const unit = app.unit, h = hw(), k = vcls(v.verdict);
    const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined;
    const capText = frac ? `${fmt(r.capacityBytes, unit)} (${Math.round(frac * 100)}% của ${h.fields.memory_gb.value} GB)` : fmt(r.capacityBytes, unit);

    const title = el("div", { className: `verdict-title ${k}` }, VERDICT_TITLE[k], v.unverified ? provisionalBadge() : null);
    const text = el("p", { className: "verdict-text" }, "Cần ", el("b", { textContent: fmt(r.used.typical, unit) }), ` (dải ${rangeGB(r.used, unit)}) trên `,
      el("b", { textContent: capText }), ` của ${shortHw(h)}. ${VERDICT_TAIL[k]}${ctxNote}`);
    const bar = fitBar({ segments: v.segments.filter((s) => s.part !== "free") as never, capacity: r.capacityBytes, band: r.used, unit,
      capLabel: `Dung lượng ${num1(r.capacityBytes, unit)} ${unit} · ${shortHw(h)}`, selected, onPick: (p) => show(p as Part) });
    bar.style.marginTop = "28px";
    const parts: [Part, string][] = [["weights", "Trọng số"], ["kv", "KV cache"], ["recurrent", "Trạng thái hồi quy"], ["free", "Còn trống"]];
    const legend = el("div", { className: "legend", style: "margin-top:12px" },
      ...parts.map(([p, l]) => el("button", { type: "button", onclick: () => show(p), "data-inspect": "1" }, swatch(p), l)),
      el("button", { type: "button", className: "end", onclick: () => show("overhead"), "data-inspect": "1" }, icon("info", 14), "Chưa tính overhead / activation"));
    const verdictCard = el("section", { className: "card pad", "aria-live": "polite" },
      el("div", { className: "verdict-row" }, verdictIcon(v.verdict, true), el("div", { className: "grow" }, title, text)), bar, legend);

    const cards = el("div", { className: "grid-4" }, ...parts.map(([p, l]) => partCard(p, l)));
    content.replaceChildren(...[modelWarning(data, cfg.model), verdictCard, cards, suggestions()].filter(Boolean) as Node[]);
    if (selected) show(selected, false);
  }

  // Breakdown card: swatch + label + number + range + note; opens the Inspector.
  function partCard(p: Part, label: string): HTMLElement {
    const { r } = last!, unit = app.unit;
    let value = "—", rng = "không áp dụng", note = "";
    if (p === "weights") {
      const q = data.quants.find((x) => x.id === cfg.quant)!;
      value = fmt(r.weights.typical, unit); rng = rangeGB(r.weights, unit);
      note = `${Math.round((r.weights.typical / r.used.typical) * 100)}% · ${q.id} = ${q.entry.value} bit/trọng số`;
    } else if (p === "kv") {
      value = fmt(r.kv.typical, unit); rng = rangeGB(r.kv, unit); note = layerMix();
    } else if (p === "recurrent") {
      if (r.recurrent && r.recurrent.typical > 0) { value = fmt(r.recurrent.typical, unit); rng = rangeGB(r.recurrent, unit); note = "Cố định, không tăng theo context"; }
      else note = r.recurrent === null && /linear|mamba/.test(JSON.stringify(data.models.find((m) => m.id === cfg.model)!.fields.layer_types?.value ?? ""))
        ? "Hồ sơ model chưa có kích thước trạng thái" : "Model không có layer hồi quy";
    } else {
      const free = r.capacityBytes - r.used.typical;
      value = free >= 0 ? fmt(free, unit) : `−${fmt(-free, unit)}`;
      rng = `${num1(r.capacityBytes - r.used.high, unit)} – ${num1(r.capacityBytes - r.used.low, unit)} ${unit}`;
      note = r.capacityBytes - r.used.high < 0 ? (free < 0 ? "Thiếu bộ nhớ ở giá trị điển hình" : "Có thể âm ở cận trên dải sai số") : "Còn dư cả ở cận trên dải sai số";
    }
    const num = el("div", { className: "num" });
    tween(num, value);
    return el("button", { type: "button", className: `card part-card${selected === p ? " sel" : ""}`, onclick: () => show(p), "data-inspect": "1", "aria-pressed": String(selected === p) },
      el("div", { className: "head" }, swatch(p), label, icon("chevron-right")), num, el("div", { className: "rng", textContent: rng }), el("div", { className: "note", textContent: note }));
  }

  // "10 layer full + 50 sliding": how the model's KV layers split, from the engine's per-layer memory.
  function kvByKind() {
    try {
      const L = buildLayers(layersInput(data, cfg)).layers;
      const by = new Map<string, { n: number; bytes: number }>();
      for (const l of L) if (l.kind === "full" || l.kind === "sliding") { const x = by.get(l.kind) ?? { n: 0, bytes: 0 }; x.n++; x.bytes += l.kv.typical; by.set(l.kind, x); }
      return by;
    } catch { return new Map<string, { n: number; bytes: number }>(); }
  }
  function layerMix(): string {
    const by = kvByKind();
    return [...by].map(([k, x]) => `${x.n} layer ${k}`).join(" + ") || "";
  }

  // "Để chắc chắn vừa": ways out when the verdict is tight or no fit. Each is a real engine run; clicking applies it.
  function suggestions(): HTMLElement | null {
    const { r } = last!, unit = app.unit;
    if (r.verdict === "fits") return null;
    type S = { ic: string; title: string; sub: string; delta: string; v: Verdict; apply: () => void };
    const out: S[] = [];
    const run = (c: Partial<Config>) => quickFit(data, { ...cfg, ...c });
    const rank = (v: Verdict) => (v === "fits" ? 0 : v === "tight" ? 1 : 2);
    // Hardware: the smallest that fits, same vendor first.
    const h = hw();
    const hwFits = data.hardware.map((x) => ({ x, f: run({ hw: x.id }) })).filter((o) => o.f?.verdict === "fits")
      .sort((a, b) => Number(a.x.vendor !== h.vendor) - Number(b.x.vendor !== h.vendor) || a.f!.capacityBytes - b.f!.capacityBytes);
    if (hwFits[0]) { const { x, f } = hwFits[0]; out.push({ ic: "microchip", title: `Đổi sang ${shortHw(x)} · ${x.fields.memory_gb.value} GB`, sub: `${hwMeta(x)} · cùng model, quant, context`,
      delta: `trống ${num1(f!.free.typical, unit)} ${unit}`, v: f!.verdict, apply: () => { cfg.hw = x.id; } }); }
    // A smaller model of the same family.
    const fam = familyOf(cfg.model), size = (id: string) => (data.models.find((m) => m.id === id)!.fields.params_total?.value as number) ?? 0;
    const small = data.models.filter((m) => m.id !== cfg.model && familyOf(m.id) === fam && size(m.id) < size(cfg.model))
      .map((m) => ({ m, f: run({ model: m.id }) })).filter((o) => o.f?.verdict === "fits").sort((a, b) => size(b.m.id) - size(a.m.id))[0];
    if (small) out.push({ ic: "box", title: `Model nhỏ hơn: ${modelName(small.m.id)}`, sub: `${modelMeta(small.m)} · cùng họ ${fam}`, delta: `${num1(small.f!.used.typical, unit)} ${unit}`,
      v: small.f!.verdict, apply: () => { cfg.model = small.m.id; } });
    // KV q8_0 in place of a 16-bit cache.
    if (/^(f16|bf16|f32)$/.test(cfg.kv) && kvDtypes.includes("q8_0" as KvDtype) && r.kv.typical > 0) {
      const f = run({ kv: "q8_0" as KvDtype });
      if (f) out.push({ ic: "memory-stick", title: `KV cache q8_0 thay vì ${cfg.kv}`, sub: "Giảm khoảng một nửa KV, chất lượng gần như không đổi",
        delta: `−${num1(r.used.typical - f.used.typical, unit)} ${unit}`, v: f.verdict, apply: () => { cfg.kv = "q8_0" as KvDtype; } });
    }
    // A lower quant.
    const qs = [...data.quants].sort((a, b) => (b.entry.value as number) - (a.entry.value as number));
    const lower = qs.slice(qs.findIndex((x) => x.id === cfg.quant) + 1).map((x) => ({ x, f: run({ quant: x.id }) })).find((o) => o.f && rank(o.f.verdict) < rank(r.verdict));
    if (lower) out.push({ ic: "ruler", title: `Quant ${lower.x.id} thay vì ${cfg.quant}`, sub: `${lower.x.entry.value} bit/trọng số · trọng số còn ${num1(lower.f!.weights.typical, unit)} ${unit}`,
      delta: `−${num1(r.used.typical - lower.f!.used.typical, unit)} ${unit}`, v: lower.f!.verdict, apply: () => { cfg.quant = lower.x.id; } });
    // A shorter context: the largest power of two that improves the verdict.
    for (let c = 2 ** Math.floor(Math.log2(cfg.ctx - 1)); c >= 4096; c /= 2) {
      const f = run({ ctx: c });
      if (f && rank(f.verdict) < rank(r.verdict)) {
        out.push({ ic: "ruler", title: `Giảm context xuống ${ctxLabel(c)}`, sub: layerMix() ? `Chỉ ${layerMix().split(" + ")[0]} tăng theo context` : "KV cache tăng theo context",
          delta: `−${num1(r.used.typical - f.used.typical, unit)} ${unit}`, v: f.verdict, apply: () => { cfg.ctx = c; } });
        break;
      }
    }
    if (!out.length) return null;
    out.sort((a, b) => rank(a.v) - rank(b.v));
    return el("section", { style: "display:flex;flex-direction:column;gap:12px" },
      el("div", { className: "section-head" }, icon("lightbulb"), el("h2", { className: "t-h3", textContent: "Cách để chạy vừa" }),
        el("span", { className: "end", textContent: "Bấm một cách để thử ngay — cấu hình được giữ khi bạn sang trang khác" })),
      ...out.slice(0, 4).map((s) => el("button", { type: "button", className: "card sugg",
        onclick: () => { s.apply(); selected = null; app.closeInspector(true); update(); } },
        el("span", { className: "picker-logo", style: "width:40px;height:40px;border-radius:10px" }, icon(s.ic, 18)),
        el("span", { className: "grow" }, el("div", { className: "t-body", style: "font-weight:500", textContent: s.title }), el("div", { className: "t-small c-secondary", textContent: s.sub })),
        el("span", { className: "t-mono c-secondary", textContent: s.delta }), badge(s.v), icon("arrow-right"))));
  }

  function show(part: Part, focus = true) {
    if (!last) return;
    selected = part;
    syncUrl();
    const { view: v, r } = last, unit = app.unit;
    const d = v.details[part];
    const range = part === "weights" ? r.weights : part === "kv" ? r.kv : part === "recurrent" ? r.recurrent : part === "free" ? r.free : null;
    let extra: Node | undefined;
    if (part === "kv") {
      const by = [...kvByKind()], tot = by.reduce((a, [, x]) => a + x.bytes, 0);
      if (by.length > 1) extra = el("div", { style: "display:flex;flex-direction:column;gap:10px;margin-top:10px" },
        el("div", { style: "display:flex;height:8px;border-radius:4px;overflow:hidden" }, ...by.map(([k, x]) => el("i", { style: `width:${(x.bytes / tot) * 100}%;background:var(--data-${k === "full" ? "kv" : "sliding"})` }))),
        ...by.map(([k, x]) => el("div", { className: "row", style: "gap:8px;font-size:14px;color:var(--text-secondary)" }, swatch(k === "full" ? "kv" : "sliding"),
          el("span", { className: "grow", textContent: `${x.n} layer ${k}` }), el("span", { className: "t-mono", style: "color:var(--text-primary)", textContent: fmt(x.bytes, unit) }))));
    }
    const head = range ? { label: d.title, value: num1(range.typical, unit), unit, sub: `dải ${num1(range.low, unit)} – ${num1(range.high, unit)} ${unit}`, extra } : undefined;
    app.inspect({ title: d.title, body: inspectorBody([d], head), onClose: () => { selected = null; syncUrl(); render(); } });
    document.querySelectorAll(".part-card").forEach((c, i) => { const p = (["weights", "kv", "recurrent", "free"] as Part[])[i]; c.classList.toggle("sel", p === part); c.setAttribute("aria-pressed", String(p === part)); });
    document.querySelectorAll(".fb-seg").forEach((s) => s.classList.toggle("sel", s.classList.contains(part)));
    void focus;
  }

  update();
}
