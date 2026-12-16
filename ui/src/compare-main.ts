// View 8 "So sánh cấu hình" (design: App · So sánh cấu hình). Each column: buildCurve + buildRoofline in the worker → buildColumn.
import { clampContext, fitInput, type UiData } from "./fitbar.ts";
import type { CurveResult } from "./curve.ts";
import { rooflineInput, type Roofline } from "./roofline.ts";
import {
  addConfig, asConfig, buildColumn, configParams, diffKeys, MAX_CONFIGS, parseConfigs, rows, sharedScale, TITLE,
  type Column, type CompareConfig, type DetailKey, type Key,
} from "./compare.ts";
import { stored } from "./shell.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, DEFAULTS, el, errorCard, field, fitBar, HW_TABS, hwItems, icon, inspectorBody, makeAsk, modelItems, picker, provisionalBadge,
  rangeGB, selectBox, vcls, verdictIcon, verdictLabel,
} from "./kit.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./worker.js");
  const content = $("content");
  let disposed = false; // a request that is still in flight when the view is left must not touch the URL
  onDispose(() => { disposed = true; });
  $("configbar").hidden = true; // every column carries its own config

  const q = new URLSearchParams(location.search);
  // No columns in the URL: start from the shared config (the one the other views carried here) and a copy of it.
  if (!q.getAll("c").length) {
    const s = stored(), has = (k: string, ids: string[]) => ids.includes(s.get(k) ?? "");
    const c = [has("model", data.models.map((m) => m.id)) ? s.get("model") : DEFAULTS.model, has("hw", data.hardware.map((h) => h.id)) ? s.get("hw") : DEFAULTS.hw,
      has("quant", data.quants.map((x) => x.id)) ? s.get("quant") : DEFAULTS.quant, Number(s.get("ctx")) > 0 ? s.get("ctx") : DEFAULTS.ctx].join(",");
    q.append("c", c); q.append("c", c);
  }
  let { configs, pin } = parseConfigs(q, data);
  let cols: (Column | string)[] = [];
  let selected: string | null = q.get("sel"); // "<column>:<detail key>"
  document.title = `FitLens — ${TITLE}`;

  const addBtn = btn("Thêm cấu hình", { ic: "plus", onclick: () => { configs = addConfig(configs, pin); update(); } });
  $("actions").append(addBtn, btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));
  app.onUnit(() => update());

  function syncUrl() {
    if (disposed) return;
    const p = new URLSearchParams(configParams(configs, pin));
    p.set("unit", app.unit);
    if (selected) p.set("sel", selected);
    // The pinned column is also the shared config the other views open with.
    const c = configs[pin];
    for (const [k, v] of [["model", c.model], ["hw", c.hw], ["quant", c.quant], ["ctx", String(c.ctx)]]) p.set(k, v);
    history.replaceState(null, "", `?${p}`);
  }

  async function compute(c: CompareConfig): Promise<Column | string> {
    try {
      const modelMax = data.models.find((x) => x.id === c.model)!.fields.max_context?.value as number | undefined;
      if (!modelMax) throw new Error("hồ sơ model chưa có max_context");
      const [{ curve }, { roofline }] = await Promise.all([
        ask<{ curve: CurveResult }>({ curve: { input: fitInput(data, asConfig(c)), modelMax } }),
        ask<{ roofline: Roofline }>({ roofline: rooflineInput(data, c) }),
      ]);
      return buildColumn(data, c, curve, roofline, app.unit);
    } catch (e) {
      return `Không tính được: ${(e as Error).message}`;
    }
  }

  async function update() {
    addBtn.toggleAttribute("disabled", configs.length >= MAX_CONFIGS);
    addBtn.title = configs.length >= MAX_CONFIGS ? `Tối đa ${MAX_CONFIGS} cấu hình` : "Thêm bản sao của cấu hình đang ghim";
    const notes = configs.map((c) => clampContext(data, asConfig(c)));
    syncUrl();
    cols = await Promise.all(configs.map(compute));
    render(notes);
  }

  const LETTER = "ABC";
  function render(notes: string[]) {
    const ok = cols.filter((c): c is Column => typeof c !== "string");
    const scale = ok.length ? sharedScale(ok) : { bytes: 1, tps: 1 };
    const pinned = typeof cols[pin] === "string" ? null : (cols[pin] as Column);
    const legend = el("div", { className: "legend" },
      ...([["weights", "Trọng số"], ["kv", "KV cache"], ["recurrent", "Trạng thái hồi quy"]] as const).map(([p, l]) => el("span", { className: "row", style: "gap:6px" }, el("i", { className: `sw sw-${p}` }), l)),
      el("span", { className: "row", style: "gap:6px" }, el("i", { className: "sw sw-upper" }), "Trần băng thông"),
      el("span", { className: "end" }, icon("info", 14), "Cùng một thang cho mọi cột · KV f16, batch 1 như số đo tốc độ"));
    content.replaceChildren(legend, el("div", { className: `grid-${Math.max(configs.length, 2) === 2 ? "2" : "3"}`, style: "align-items:start" },
      ...configs.map((c, i) => column(c, i, cols[i], pinned, scale, notes[i]))));
    if (selected) { const [ci, key] = selected.split(":"); if (typeof cols[Number(ci)] === "object") show(Number(ci), key as DetailKey); }
  }

  function column(c: CompareConfig, i: number, col: Column | string, pinned: Column | null, scale: { bytes: number; tps: number }, note: string): HTMLElement {
    const isPin = i === pin, unit = app.unit;
    const diff = isPin ? [] : diffKeys(c, configs[pin]);
    const set = (k: Key, v: string | number) => { (c as unknown as Record<Key, string | number>)[k] = v; update(); };
    const ctxIn = el("input", { className: "input mono", type: "number", min: "1", step: "1", value: String(c.ctx), "aria-label": "Context (token)" });
    ctxIn.onchange = () => { if (Number(ctxIn.value) >= 1) set("ctx", Math.floor(Number(ctxIn.value))); };
    const fields: Record<Key, HTMLElement> = {
      model: picker({ label: "Model", items: modelItems(data), value: c.model, placeholder: "Tìm model", onPick: (v) => set("model", v) }),
      hw: picker({ label: "Phần cứng", items: hwItems(data), value: c.hw, tabs: HW_TABS, placeholder: "Tìm phần cứng", onPick: (v) => set("hw", v) }),
      quant: field("Quant", selectBox(data.quants.map((x) => ({ id: x.id, label: `${x.id} · ${x.entry.value} bit` })), c.quant, (v) => set("quant", v), "Quant")),
      ctx: field("Context", ctxIn),
    };
    for (const k of diff) { fields[k].classList.add("diff"); fields[k].title = "Khác cấu hình đang ghim"; }
    const head = el("div", { className: "row", style: "gap:10px" },
      el("span", { className: "picker-logo", style: `width:32px;height:32px;font-weight:600;${isPin ? "background:var(--accent-subtle);color:var(--accent)" : ""}`, textContent: LETTER[i] }),
      el("span", { className: "t-h4 grow", textContent: `Cấu hình ${LETTER[i]}` }),
      isPin ? badge("accent", "Đã ghim") : btn(null, { kind: "ghost s", ic: "pin", title: "Ghim làm mốc so sánh", onclick: () => { pin = i; selected = null; update(); } }),
      configs.length > 1 ? btn(null, { kind: "ghost s", ic: "x", title: `Bỏ cấu hình ${LETTER[i]}`, onclick: () => {
        configs = configs.filter((_, k) => k !== i); pin = pin === i ? 0 : pin > i ? pin - 1 : pin; selected = null; update(); } }) : null);
    const box = el("section", { className: `card pad-m${isPin ? " sel" : ""}`, style: "gap:16px", "aria-label": `Cấu hình ${LETTER[i]}` }, head,
      el("div", { style: "display:flex;flex-direction:column;gap:10px" }, ...Object.values(fields)));
    if (typeof col === "string") { box.append(errorCard(col)); return box; }

    const v = col.view, k = vcls(v.verdict);
    box.append(
      el("div", { className: "row", style: "gap:10px;align-items:flex-start" }, verdictIcon(v.verdict),
        el("div", { className: "grow" }, el("div", { className: `verdict-title ${k}`, style: "font-size:16px;line-height:22px", textContent: verdictLabel(v.verdict) }),
          el("div", { className: "t-mono-s c-tertiary", textContent: `cần ${rangeGB(v.band, unit)}${note}` })),
        col.unverified ? provisionalBadge() : null),
      fitBar({ segments: v.segments.filter((s) => s.part !== "free") as never, capacity: v.capacity, band: v.band, unit, capLabel: `${(v.capacity / (unit === "GB" ? 1e9 : 2 ** 30)).toFixed(0)} ${unit}`,
        scale: scale.bytes, height: 28, showBand: false, onPick: (p) => show(i, `mem.${p}` as DetailKey) }),
      el("div", { className: "kv-table" }, ...rows(col, pinned ?? col, unit, isPin || !pinned).map((r) =>
        el("button", { type: "button", className: "kv-row", style: "grid-template-columns:minmax(80px,1fr) minmax(0,2fr);text-align:left", onclick: () => show(i, r.key), "data-inspect": "1" },
          el("span", { className: "t-small c-secondary", textContent: r.label }),
          el("span", { className: "v", style: "white-space:normal" }, r.value, r.delta ? el("span", { className: "t-mono-s c-tertiary", textContent: ` ${r.delta}` }) : "")))),
      speedBar(col, scale.tps, i));
    return box;
  }

  // 0 → shared max token/s: predicted band as a bar, the bandwidth ceiling as a tick.
  function speedBar(col: Column, max: number, i: number): HTMLElement {
    const r = col.roof, pc = (x: number) => `${Math.min(100, (x / max) * 100)}%`;
    return el("button", { type: "button", style: "display:flex;flex-direction:column;gap:6px;text-align:left", onclick: () => show(i, r.predicted ? "speed.predicted" : "speed.upper"), "data-inspect": "1",
      "aria-label": `Tốc độ decode, trần ${r.upper.typical.toFixed(0)} token/s` },
      el("div", { className: "row t-small c-secondary" }, el("span", { className: "grow", textContent: "Tốc độ decode" }),
        el("span", { className: "t-mono-s", textContent: r.predicted ? `${r.predicted.typical.toFixed(0)} tok/s` : "chỉ có trần" })),
      el("div", { style: "position:relative;height:10px;border-radius:5px;background:var(--bg-hover)" },
        r.predicted ? el("i", { style: `position:absolute;left:0;top:0;bottom:0;width:${pc(r.predicted.typical)};border-radius:5px;background:var(--data-weights)` }) : "",
        r.predicted ? el("i", { style: `position:absolute;top:2px;bottom:2px;left:${pc(r.predicted.low)};width:calc(${pc(r.predicted.high)} - ${pc(r.predicted.low)});background:var(--data-band);opacity:.5` }) : "",
        el("i", { style: `position:absolute;top:-4px;bottom:-4px;width:3px;border-radius:1px;left:calc(${pc(r.upper.typical)} - 1px);background:var(--data-capacity)`, title: "Trần băng thông" })),
      el("div", { className: "row t-mono-s c-tertiary" }, el("span", { className: "grow", textContent: "0" }), el("span", { textContent: `${max.toFixed(0)} tok/s` })));
  }

  function show(i: number, key: DetailKey) {
    const col = cols[i];
    if (typeof col === "string" || !col) return;
    selected = `${i}:${key}`;
    syncUrl();
    const d = col.details[key];
    app.inspect({ title: `${LETTER[i]} · ${d.title}`, body: inspectorBody([d]), onClose: () => { selected = null; syncUrl(); } });
  }

  update();
}
