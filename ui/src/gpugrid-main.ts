// View 4 "Nhiều GPU · offload" (design: App · Nhiều GPU). Numbers: buildGrid (engine layer split, llama.cpp rules) in the worker.
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, parseSwa, parseNku, clampContext, type UiData } from "./fitbar.ts";
import { cellDetails, cellText, gridInput, isUnverified, spans, summary, tensorSplit, TITLE, type Cell, type GridConfig, type GridResult, type PartKey } from "./gpugrid.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, DEFAULTS, el, errorCard, field, HW_TABS, hwItems, icon, inspectorBody, makeAsk, modelName, modelWarning, num1, picker, pickId, posInt,
  provisionalBadge, shortHw, swatch, verdictIcon,
} from "./kit.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./worker.js");
  const content = $("content");
  let disposed = false; // a request that is still in flight when the view is left must not touch the URL
  onDispose(() => { disposed = true; });
  const { kvDtypes } = await ask<{ kvDtypes: KvDtype[] }>();

  const q = new URLSearchParams(location.search);
  const hwIds = data.hardware.map((h) => h.id);
  const parseList = (s: string | null) => {
    const xs = (s ?? "").split(",").filter((x) => x.trim() !== "").map(Number);
    return xs.length && xs.every((x) => x >= 0 && Number.isFinite(x)) ? xs : null;
  };
  const gpus = (q.get("gpus") ?? "").split(",").filter((id) => hwIds.includes(id));
  const hw0 = pickId(q, "hw", hwIds, DEFAULTS.hw);
  const cfg: GridConfig = {
    model: pickId(q, "model", data.models.map((m) => m.id), DEFAULTS.model),
    quant: pickId(q, "quant", data.quants.map((x) => x.id), DEFAULTS.quant),
    kv: pickId(q, "kv", ["f16", ...kvDtypes], "f16") as KvDtype,
    ctx: posInt(q, "ctx", DEFAULTS.ctx), seq: posInt(q, "seq", 1), ub: parseUb(q), swa: parseSwa(q), nku: parseNku(q),
    gpus: gpus.length ? gpus : [hw0, hw0],
    ts: parseList(q.get("ts")),
    // llama.cpp convention: any ngl above n_layer offloads every layer and the output.
    ngl: q.get("ngl") !== null && q.get("ngl") !== "" && Number(q.get("ngl")) >= 0 ? Math.floor(Number(q.get("ngl"))) : 999,
    ram: Number(q.get("ram")) > 0 ? Number(q.get("ram")) : null,
  };
  let sel: string | null = q.get("sel"); // "<cell index>.<part>"
  let result: GridResult | null = null;
  let notes = "";
  document.title = `FitLens — ${TITLE}`;

  $("actions").append(
    btn("Thêm GPU", { ic: "plus", onclick: () => { cfg.gpus.push(cfg.gpus[cfg.gpus.length - 1]); cfg.ts = null; update(); } }),
    btn("Sao chép lệnh", { ic: "copy", onclick: () => copy(command()) }));

  const numInput = (value: string, aria: string, onSet: (v: string) => void, placeholder = "") => {
    const i = el("input", { className: "input mono", value, placeholder, "aria-label": aria, style: "width:100%" });
    i.onchange = () => { onSet(i.value.trim()); update(); };
    return i;
  };
  app.config({
    cfg: cfg as never, fields: ["model", "quant", "ctx", "kv"], kvs: kvDtypes, onChange: update,
    extra: () => [
      field("-ngl", numInput(String(cfg.ngl), "Số layer lên GPU (-ngl)", (v) => { if (v !== "" && Number(v) >= 0) cfg.ngl = Math.floor(Number(v)); }), "f-num"),
      field("-ts", numInput(cfg.ts?.join(",") ?? "", "Tỉ lệ chia (-ts)", (v) => { cfg.ts = parseList(v); }, tensorSplit(data, cfg).join(",")), "f-num"),
    ],
    advanced: () => [
      { label: "RAM máy (GB)", value: cfg.ram == null ? "" : String(cfg.ram), min: 1, placeholder: "chưa nhập", onSet: (v) => { cfg.ram = Number(v) > 0 ? Number(v) : null; } },
      { label: "Số sequence", value: String(cfg.seq), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", value: String(cfg.ub), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, value: cfg.swa ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, value: cfg.nku ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.nku = v === "1"; } },
    ],
    advancedNote: "RAM dùng cho layer chạy trên CPU khi -ngl nhỏ hơn số layer.",
  });
  app.onUnit(() => { syncUrl(); if (result) render(); });

  function syncUrl() {
    if (disposed) return;
    const p = new URLSearchParams({ model: cfg.model, hw: cfg.gpus[0], quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0",
      gpus: cfg.gpus.join(","), ngl: String(cfg.ngl), unit: app.unit });
    if (cfg.ts) p.set("ts", cfg.ts.join(","));
    if (cfg.ram != null) p.set("ram", String(cfg.ram));
    if (sel != null) p.set("sel", sel);
    history.replaceState(null, "", `?${p}`);
  }

  async function update() {
    notes = clampContext(data, cfg as never) + (cfg.ts && cfg.ts.length !== cfg.gpus.length ? ` Tỉ lệ chia cần ${cfg.gpus.length} số, đang dùng dung lượng từng GPU.` : "");
    app.refresh();
    syncUrl();
    try {
      result = (await ask<{ grid: GridResult }>({ grid: gridInput(data, cfg) })).grid;
      if (sel && !result.cells[Number(sel.split(".")[0])]) sel = null;
      render();
    } catch (e) {
      result = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  function command() {
    const kv = cfg.kv === "f16" ? "" : ` -ctk ${cfg.kv} -ctv ${cfg.kv}`;
    return `llama-server -m ${modelName(cfg.model)}-${cfg.quant}.gguf -ngl ${cfg.ngl} -ts ${tensorSplit(data, cfg).join(",")} -c ${cfg.ctx} -ub ${cfg.ub}${cfg.swa ? " --swa-full" : ""}${cfg.nku ? " --no-kv-unified" : ""}${kv}`;
  }
  function copy(text: string) { navigator.clipboard?.writeText(text).then(() => app.toast("Đã sao chép lệnh"), () => app.toast("Không sao chép được")); }

  // The device verdict worst-first for the header; "open"/"no_capacity" read as tight (no claim of fit).
  const rank = (c: Cell) => ({ no_fit: 0, tight: 1, open: 2, no_capacity: 3, fits: 4 })[c.verdict];
  const asVerdict = (c: Cell) => (c.verdict === "no_fit" ? "no_fit" : c.verdict === "fits" ? "fits" : "tight");

  function render() {
    const r = result!, unit = app.unit;
    const order = [...r.cells.keys()].filter((i) => r.cells[i].device !== "cpu").concat(r.cells.findIndex((c) => c.device === "cpu")).filter((i) => i >= 0);
    const worst = [...r.cells].sort((a, b) => rank(a) - rank(b))[0];
    const head = el("section", { className: "card pad", style: "gap:16px" },
      el("div", { className: "verdict-row" }, verdictIcon(asVerdict(worst), true),
        el("div", { className: "grow" }, el("div", { className: `verdict-title ${asVerdict(worst) === "no_fit" ? "nofit" : asVerdict(worst)}` }, summary(data, cfg, r, unit).split(". ")[0],
          isUnverified(data, cfg) ? provisionalBadge() : null),
          el("p", { className: "verdict-text", textContent: `${cfg.gpus.length} GPU · trọng số ${num1(r.weights.typical, unit)} ${unit} (dải ${num1(r.weights.low, unit)} – ${num1(r.weights.high, unit)}).${notes}` }))),
      el("div", { className: "code", style: "flex-direction:row;align-items:center;gap:12px" },
        el("span", { className: "grow k", textContent: command() }), btn(null, { kind: "ghost s", ic: "copy", title: "Sao chép lệnh", onclick: () => copy(command()) })));

    const cards = el("div", { className: `grid-${Math.min(4, Math.max(3, order.length))}` }, ...order.map((i) => deviceCard(i)));
    content.replaceChildren(...[modelWarning(data, cfg.model), head, cards, layerMap(order)].filter(Boolean) as Node[]);
    if (sel) show(sel);
  }

  function deviceCard(i: number): HTMLElement {
    const r = result!, c = r.cells[i], unit = app.unit, t = cellText(data, cfg, c, unit);
    const cpu = c.device === "cpu";
    // Vertical bar on the device's own capacity: weights, KV, recurrent from the bottom.
    const capH = 120, scale = Math.max(c.capacity ?? 0, c.known.high) || 1;
    const h = (b: number) => (b / scale) * capH;
    const stack = el("div", { style: `position:relative;width:44px;height:${capH}px;border-radius:6px;border:1px dashed var(--border-strong);display:flex;flex-direction:column-reverse;overflow:hidden;flex:none` },
      ...([["weights", c.weights?.typical ?? 0], ["kv", c.kv.typical], ["recurrent", c.recurrent?.typical ?? 0]] as const)
        .filter(([, b]) => b > 0).map(([p, b]) => el("i", { style: `height:${h(b)}px;background:var(--data-${p});flex:none` })));
    const sub = (k: PartKey, sw: string, label: string, val: string) => el("button", { type: "button", className: "row", style: "gap:8px;font-size:13px;color:var(--text-secondary);text-align:left;padding:2px 0",
      onclick: () => show(`${i}.${k}`), "data-inspect": "1" }, swatch(sw), el("span", { className: "grow", textContent: label }), el("span", { className: "t-mono-s", style: "color:var(--text-primary)", textContent: val }));
    const top = cpu
      ? el("div", { className: "row", style: "gap:8px" }, el("span", { className: "picker-logo" }, icon("server")), el("div", { className: "grow" },
        el("div", { className: "t-body", style: "font-weight:500", textContent: "CPU / RAM" }), el("div", { className: "t-small c-tertiary", textContent: "Offload · chậm" })))
      : el("div", { className: "row", style: "gap:8px;align-items:flex-end" },
        picker({ label: `GPU ${c.device}`, items: hwItems(data), value: cfg.gpus[c.device as number], tabs: HW_TABS, placeholder: "Tìm phần cứng", cls: "grow",
          onPick: (id) => { cfg.gpus[c.device as number] = id; update(); } }),
        cfg.gpus.length > 1 ? btn(null, { kind: "ghost icon", ic: "x", title: `Bỏ GPU ${c.device}`, onclick: () => { cfg.gpus.splice(c.device as number, 1); cfg.ts = null; sel = null; update(); } }) : null);
    const used = (c.weights ? c.known.typical : c.kv.typical + (c.recurrent?.typical ?? 0));
    return el("section", { className: `card pad-m${sel?.startsWith(`${i}.`) ? " sel" : ""}`, style: "gap:14px", "aria-label": t.name },
      top,
      el("div", { className: "row", style: "gap:16px;align-items:flex-end" }, stack,
        el("div", { className: "grow", style: "display:flex;flex-direction:column;gap:4px" },
          el("button", { type: "button", className: "t-small c-secondary", style: "text-align:left", onclick: () => show(`${i}.layers`), textContent: t.layers }),
          el("div", { className: "t-num-m" }, `${num1(used, unit)}`, el("small", { className: "c-secondary", textContent: c.capacity != null ? ` / ${num1(c.capacity, unit)} ${unit}` : ` ${unit}` })),
          el("div", { className: "t-mono-s c-tertiary", textContent: `dải ${num1(c.known.low, unit)} – ${num1(c.known.high, unit)}` }),
          el("div", {}, c.verdict === "open" ? badge("tight", "Chưa kết luận") : c.verdict === "no_capacity" ? badge("tight", "Chưa nhập RAM") : badge(c.verdict)))),
      el("div", { style: "display:flex;flex-direction:column;gap:2px" },
        sub("weights", "weights", "Trọng số", c.weights ? num1(c.weights.typical, unit) : "chưa có"),
        sub("kv", "kv", "KV cache", num1(c.kv.typical, unit)),
        ...(t.recurrent ? [sub("recurrent", "recurrent", "Hồi quy", c.recurrent ? num1(c.recurrent.typical, unit) : "chưa có")] : []),
        sub("capacity", "line", "Dung lượng", c.capacity != null ? num1(c.capacity, unit) : "chưa nhập")));
  }

  // Layer → device strip: one tick per layer, coloured by device.
  function layerMap(order: number[]): HTMLElement {
    const r = result!;
    const n = r.cells.reduce((a, c) => a + c.layers.length, 0);
    const colors = ["var(--data-weights)", "var(--data-kv)", "var(--data-recurrent)", "var(--data-sliding)", "var(--accent)", "var(--data-kv-2)"];
    const color = (c: Cell) => (c.device === "cpu" ? "var(--text-tertiary)" : colors[(c.device as number) % colors.length]);
    const owner = new Array<Cell | undefined>(n);
    for (const c of r.cells) for (const l of c.layers) owner[l] = c;
    return el("section", { className: "card pad", style: "gap:12px" },
      el("div", { className: "section-head" }, icon("layers"), el("h2", { className: "t-h3", textContent: "Layer → thiết bị" }), el("span", { className: "end", textContent: `${n} layer · chia theo -ngl và -ts như llama.cpp` })),
      el("div", { style: "display:flex;gap:1px;height:20px;border-radius:4px;overflow:hidden" }, ...owner.map((c, l) => el("i", { style: `flex:1;background:${c ? color(c) : "var(--bg-hover)"}`, title: `Layer ${l}` }))),
      el("div", { className: "legend" }, ...order.map((i) => {
        const c = r.cells[i];
        return el("button", { type: "button", onclick: () => show(`${i}.layers`) }, el("i", { className: "sw", style: `background:${color(c)}` }),
          c.device === "cpu" ? "CPU" : `GPU ${c.device} · ${shortHw(data.hardware.find((h) => h.id === cfg.gpus[c.device as number])!)}`,
          el("span", { className: "rng", textContent: c.layers.length ? spans(c.layers) : "—" }));
      })));
  }

  function show(key: string) {
    const [i, part] = key.split(".") as [string, PartKey];
    const r = result!;
    if (!r.cells[Number(i)]) return;
    sel = key;
    syncUrl();
    const d = cellDetails(data, cfg, r, Number(i), app.unit)[part];
    app.inspect({ title: d.title, body: inspectorBody([d]), onClose: () => { sel = null; syncUrl(); document.querySelectorAll(".card.sel").forEach((x) => x.classList.remove("sel")); } });
  }

  update();
}
