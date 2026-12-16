// View 5 "Chọn quant" (design: App · Chọn quant). One fitMemory per cell in the matrix worker → buildMatrix. The selected cell is the current config.
import type { FitResult } from "../../engine/src/fit.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, parseSwa, parseNku, clampContext, type Config, type UiData } from "./fitbar.ts";
import { buildMatrix, gridInputs, TITLE, type Matrix } from "./matrix.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, ctxLabel, DEFAULTS, el, errorCard, icon, inspectorBody, makeAsk, modelWarning, num1, pickId, posInt, provisionalBadge, shortHw, vcls,
} from "./kit.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./matrix-worker.js");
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
  let last: { m: Matrix; results: FitResult[] } | null = null;
  let ctxNote = "";
  document.title = `FitLens — ${TITLE}`;
  $("actions").append(btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));

  app.config({
    cfg, fields: ["model", "hw", "kv"], kvs: kvDtypes, onChange: update,
    advanced: () => [
      { label: "Số sequence", value: String(cfg.seq), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", value: String(cfg.ub), min: 1, onSet: (v) => { if (Number(v) >= 1) cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, value: cfg.swa ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, value: cfg.nku ? "1" : "0", min: 0, max: 1, onSet: (v) => { cfg.nku = v === "1"; } },
    ],
  });
  app.onUnit(() => { syncUrl(); update(); });

  function syncUrl() {
    if (disposed) return;
    history.replaceState(null, "", `?${new URLSearchParams({ model: cfg.model, hw: cfg.hw, quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), swa: cfg.swa ? "1" : "0", nku: cfg.nku ? "1" : "0", unit: app.unit })}`);
  }

  async function update() {
    ctxNote = clampContext(data, cfg);
    app.refresh();
    syncUrl();
    try {
      const { results } = await ask<{ results: FitResult[] }>({ inputs: gridInputs(data, cfg) });
      last = { m: buildMatrix(data, cfg, results, app.unit), results };
      render();
    } catch (e) {
      last = null;
      content.replaceChildren(errorCard(`Không tính được cấu hình này: ${(e as Error).message}`));
    }
  }

  const bpw = (id: string) => data.quants.find((x) => x.id === id)!.entry.value as number;

  function render() {
    const { m, results } = last!, unit = app.unit, cols = m.contexts.length;
    const h = data.hardware.find((x) => x.id === cfg.hw)!;
    // Column for the recommendation: the current context, or the nearest step below it.
    const col = Math.max(0, m.contexts.reduce((k, n, j) => (n <= cfg.ctx ? j : k), 0));
    const rows = m.quants.map((_, i) => i).sort((a, b) => bpw(m.quants[b]) - bpw(m.quants[a])); // most bits first
    const best = rows.find((i) => m.cells[i][col].verdict === "fits");
    const banner = best != null
      ? el("div", { className: "banner", style: "display:flex;align-items:center;gap:16px" }, icon("sparkles", 20),
        el("div", { className: "grow" }, el("div", { className: "t-body", style: "font-weight:500" }, el("b", { textContent: m.quants[best] }), ` là mức cao nhất chắc chắn vừa ở ${ctxLabel(m.contexts[col])} trên ${shortHw(h)}`),
          el("div", { className: "t-small c-secondary", textContent: `Cần ${m.cells[best][col].typical} (dải ${m.cells[best][col].range})${ctxNote}` })),
        cfg.quant === m.quants[best] && cfg.ctx === m.contexts[col] ? badge("accent", "Đang dùng")
          : btn(`Dùng ${m.quants[best]} · ${ctxLabel(m.contexts[col])}`, { kind: "primary", onclick: () => pick(m.quants[best], m.contexts[col]) }))
      : el("div", { className: "alert info", role: "status" }, icon("info"), `Không quant nào chắc chắn vừa ở ${ctxLabel(m.contexts[col])} trên ${shortHw(h)}.${ctxNote}`);

    const grid = el("div", { role: "grid", "aria-label": "Quant × context", style: `display:grid;grid-template-columns:minmax(150px,1.2fr) repeat(${cols},minmax(84px,1fr));gap:6px;min-width:${150 + cols * 90}px` },
      el("div", { role: "columnheader", className: "t-overline c-tertiary", style: "align-self:end;padding:0 4px 6px", textContent: "Quant \\ context" }),
      ...m.contexts.map((n) => el("div", { role: "columnheader", className: "t-mono-s c-secondary", style: "text-align:center;align-self:end;padding-bottom:6px", textContent: ctxLabel(n) })),
      ...rows.flatMap((i) => {
        const quant = m.quants[i];
        return [
          el("div", { role: "rowheader", style: "display:flex;flex-direction:column;justify-content:center;padding:0 4px" },
            el("span", { className: "t-mono", style: "font-weight:500;color:var(--text-primary)", textContent: quant }),
            el("span", { className: "t-small c-tertiary", textContent: `${bpw(quant).toFixed(2)} bit · trọng số ${num1(results[i * cols].weights.typical, unit)} ${unit}` })),
          ...m.cells[i].map((c) => {
            const k = vcls(c.verdict), on = c.quant === cfg.quant && c.ctx === cfg.ctx;
            return el("button", { type: "button", role: "gridcell", "aria-selected": String(on), onclick: () => pick(c.quant, c.ctx),
              title: `${c.quant} · ${ctxLabel(c.ctx)}: ${c.typical} (dải ${c.range})`,
              style: `display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;padding:10px 4px;border-radius:8px;background:var(--status-${k}-subtle);`
                + `border:${on ? "2px solid var(--accent)" : `1px ${k === "tight" ? "dashed" : "solid"} var(--status-${k}-border)`}` },
              el("span", { className: "t-mono", style: `color:var(--status-${k});font-weight:500`, textContent: c.typical }),
              el("span", { className: "t-mono-s c-tertiary", textContent: c.range.replace(/ (GB|GiB)/g, "") }));
          }),
        ];
      }));

    const legend = el("div", { className: "legend" }, badge("fits"), badge("tight"), badge("no_fit"),
      el("span", { className: "end" }, icon("info", 14), "Ô viền đứt: kết quả phụ thuộc sai số của engine. Bấm ô để chọn quant và context."),
      m.cells.flat().some((c) => c.unverified) ? provisionalBadge() : null);
    content.replaceChildren(...[modelWarning(data, cfg.model), banner,
      el("section", { className: "card pad", style: "gap:16px;overflow-x:auto" }, grid), legend].filter(Boolean) as Node[]);
    if (app.inspecting()) inspect();
  }

  function pick(quant: string, ctx: number) {
    cfg.quant = quant; cfg.ctx = ctx;
    syncUrl();
    render();
    inspect();
  }

  function inspect() {
    const { m } = last!;
    const c = m.cells.flat().find((x) => x.quant === cfg.quant && x.ctx === cfg.ctx);
    if (!c) return;
    const ds = ["weights", "kv", "recurrent"].map((k) => c.details[k]).filter(Boolean);
    app.inspect({ title: `${c.quant} · ${ctxLabel(c.ctx)}`, body: inspectorBody(ds, { label: "Tổng cần", value: c.typical.replace(/ (GB|GiB)$/, ""), unit: app.unit, sub: `dải ${c.range}` }) });
  }

  update();
}
