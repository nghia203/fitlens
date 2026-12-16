// View 6 "Phục vụ · vLLM" (design: App · Phục vụ). Numbers: engine simulateConcurrency (vLLM block pool) in the worker → buildServe.
import type { KvDtype } from "../../engine/src/memory.ts";
import { VLLM_DEFAULT_BLOCK_SIZE } from "../../engine/src/concurrency.ts";
import type { UiData } from "./fitbar.ts";
import {
  defaultUtil, errorText, fmtCount, fmtTps, isUnverified, serveDetails, serveInput, summary, TITLE, userDetail, VLLM_KV, WEIGHT_DTYPES, WEIGHT_NOTE,
  type PartKey, type ServeConfig, type ServeResult,
} from "./serve.ts";
import type { ViewEnv } from "./router.ts";
import {
  $, badge, btn, DEFAULTS, el, errorCard, field, icon, inspectorBody, makeAsk, modelWarning, num1, onWidth, pickId, provisionalBadge, segmented, shortHw, statCard, swatch,
} from "./kit.ts";

export async function mount({ app, data, onDispose }: ViewEnv) {
  const ask = makeAsk("./worker.js");
  const content = $("content");
  let disposed = false; // a request that is still in flight when the view is left must not touch the URL
  onDispose(() => { disposed = true; });
  const { support } = await ask<{ support: { id: string; error: string | null }[] }>({ support: data });
  // Models the vLLM pool model does not cover are left out of the list and named with the reason.
  const models = data.models.filter((m) => support.find((s) => s.id === m.id)?.error == null);
  const excluded = support.filter((s) => s.error != null);

  const q = new URLSearchParams(location.search);
  // No usable model in the URL: the design default if vLLM covers it, else the largest covered model whose 16-bit weights take under 80% of the card.
  function fallbackModel(): string | undefined {
    if (models.some((m) => m.id === DEFAULTS.model)) return DEFAULTS.model;
    const hw = data.hardware.find((h) => h.id === pickId(q, "hw", data.hardware.map((x) => x.id), DEFAULTS.hw))!;
    const size = (m: (typeof models)[number]) => (m.fields.params_total?.value as number | undefined) ?? Infinity;
    return models.filter((m) => size(m) * 2 < (hw.fields.memory_gb.value as number) * 1e9 * 0.8).sort((a, b) => size(b) - size(a))[0]?.id;
  }
  const int = (key: string, min: number, dflt: number) => (q.get(key) !== null && q.get(key) !== "" && Number(q.get(key)) >= min ? Math.floor(Number(q.get(key))) : dflt);
  const urlUtil = Number(q.get("util"));
  const cfg: ServeConfig = {
    model: pickId(q, "model", models.map((m) => m.id), fallbackModel()),
    hw: pickId(q, "hw", data.hardware.map((h) => h.id), DEFAULTS.hw),
    wdtype: pickId(q, "wdtype", WEIGHT_DTYPES.map((w) => w.id)),
    kv: pickId(q, "kv", VLLM_KV, "bf16") as KvDtype,
    util: urlUtil > 0 && urlUtil <= 1 && urlUtil !== defaultUtil(data) ? urlUtil : null,
    block: int("block", 1, VLLM_DEFAULT_BLOCK_SIZE),
    users: int("users", 0, 32),
    prompt: int("prompt", 0, 4000),
    output: int("output", 0, 1000),
  };
  let sel: string | null = q.get("sel"); // a PartKey or "u<index>"
  let result: ServeResult | null = null;
  document.title = `FitLens — ${TITLE}`;
  $("actions").append(btn("Sao chép liên kết", { ic: "copy", onclick: () => app.copyLink() }));

  app.config({
    cfg, fields: ["model", "hw", "kv"], models, kvs: VLLM_KV, onChange: update,
    extra: () => [field("Trọng số", segmented(WEIGHT_DTYPES.map((w) => ({ id: w.id, label: w.id.toUpperCase(), title: w.label })), cfg.wdtype,
      (id) => { cfg.wdtype = id; update(); }, { label: "Kiểu trọng số" }))],
  });
  app.onUnit(() => { syncUrl(); if (result) render(); });

  function syncUrl() {
    if (disposed) return;
    const p = new URLSearchParams({ model: cfg.model, hw: cfg.hw, wdtype: cfg.wdtype, kv: cfg.kv, block: String(cfg.block),
      users: String(cfg.users), prompt: String(cfg.prompt), output: String(cfg.output), unit: app.unit });
    if (cfg.util != null) p.set("util", String(cfg.util));
    if (sel != null) p.set("sel", sel);
    history.replaceState(null, "", `?${p}`);
  }

  async function update() {
    app.refresh();
    syncUrl();
    try {
      result = (await ask<{ serve: ServeResult }>({ serve: serveInput(data, cfg) })).serve;
      if (sel?.startsWith("u") && !result.r.allocation[Number(sel.slice(1))]) sel = null;
      render();
    } catch (e) {
      result = null;
      content.replaceChildren(inputs(), errorCard(errorText((e as Error).message)));
    }
  }

  // Input row: vLLM knobs and the load (users, average prompt and output).
  function inputs(): HTMLElement {
    const util = cfg.util ?? defaultUtil(data);
    const num = (label: string, value: string, set: (v: string) => void, opts: { step?: string; min?: string; max?: string; title?: string } = {}) => {
      const i = el("input", { className: "input mono", type: "number", value, step: opts.step ?? "1", min: opts.min ?? "0", max: opts.max ?? "", title: opts.title ?? "", "aria-label": label });
      i.onchange = () => { set(i.value.trim()); update(); };
      return field(label, i);
    };
    const int1 = (k: "block" | "users" | "prompt" | "output", min: number) => (v: string) => { if (v !== "" && Number(v) >= min) cfg[k] = Math.floor(Number(v)); };
    return el("section", { className: "card pad-m", style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px" },
      num("gpu_memory_utilization", util == null ? "" : String(util), (v) => { const x = Number(v); cfg.util = v === "" ? null : x > 0 && x <= 1 ? x : cfg.util; },
        { step: "0.01", min: "0.05", max: "1", title: cfg.util == null ? "mặc định của vLLM (data/runtimes/vllm.json)" : "bạn nhập" }),
      num("block_size", String(cfg.block), int1("block", 1)),
      num("Số người", String(cfg.users), int1("users", 0)),
      num("Prompt TB (token)", String(cfg.prompt), int1("prompt", 0)),
      num("Output TB (token)", String(cfg.output), int1("output", 0)));
  }

  function render() {
    const s = result!, r = s.r, unit = app.unit;
    const cap = r.blocksPerUser ? Math.floor(r.totalBlocks.typical / r.blocksPerUser) : 0;
    const served = r.usersServed.typical, full = served < cfg.users;
    const stats = el("div", { className: "grid-4" },
      statCard("Pool KV", "database", r.kvPool.typical > 0 ? `${num1(r.kvPool.typical, unit)} ${unit}` : "0", `${fmtCount(r.totalBlocks)} block × ${r.blockSize} token`, { onclick: () => show("pool") }),
      statCard("Mỗi người", "users", `${r.blocksPerUser} block`, `${r.tokensPerUser} token · ${num1(r.blocksPerUser * r.bytesPerBlock.typical * 1000, unit)} M${unit === "GB" ? "B" : "iB"}`, { onclick: () => show("served") }),
      statCard("Tối đa đồng thời", null, String(cap), "người, giá trị điển hình", { dot: "fits", color: "fits", onclick: () => show("blocks") }),
      statCard("Đang yêu cầu", null, `${served} / ${cfg.users}`, full ? `${fmtCount(r.usersQueued)} người phải chờ` : "không ai phải chờ", { dot: full ? "nofit" : "fits", color: full ? "nofit" : undefined, onclick: () => show(full ? "queued" : "served") }));

    const head = el("section", { className: "card pad", style: "gap:16px" },
      el("div", { className: "row", style: "gap:12px;flex-wrap:wrap" }, el("span", { className: "t-h3 grow", textContent: summary(data, cfg, s).replace(/ — dùng dữ liệu.*/, "") }),
        isUnverified(data, cfg) ? provisionalBadge() : null,
        r.perUserTps && r.kvPool.typical > 0 ? el("button", { type: "button", className: "badge", onclick: () => show("tps"), "data-inspect": "1" }, icon("zap", 12), `${fmtTps(r.perUserTps)} mỗi người`) : null),
      memBar(),
      el("div", { className: "legend" },
        ...([["weights", "Trọng số", "weights"], ["overhead", "Null block", "null"], ["kv", "KV người dùng", "pool"], ["free", "Block trống", "free"], ["band", "Ngoài gpu_memory_utilization", "reserve"]] as [string, string, PartKey][])
          .map(([sw, l, k]) => el("button", { type: "button", onclick: () => show(k), "data-inspect": "1" }, swatch(sw), l))));

    const box = el("div", { tabIndex: 0, role: "slider", "aria-label": "Chọn người trong pool", style: "position:relative;outline-offset:4px" });
    box.onkeydown = (e) => {
      const n = r.allocation.length;
      if (!n) return;
      const cur = sel?.startsWith("u") ? Number(sel.slice(1)) : -1;
      const next = e.key === "ArrowRight" ? cur + 1 : e.key === "ArrowLeft" ? cur - 1 : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : null;
      if (next == null) return;
      e.preventDefault();
      show(`u${Math.min(n - 1, Math.max(0, next))}`);
    };
    const selUser = sel?.startsWith("u") ? Number(sel.slice(1)) : null;
    const pool = el("section", { className: "card pad", style: "gap:14px" },
      el("div", { className: "section-head" }, icon("grid-3x3"), el("h2", { className: "t-h3", textContent: `Pool KV · ${r.totalBlocks.typical} ô` }),
        selUser != null && r.allocation[selUser] ? badge("accent", `Người ${selUser + 1}`) : null,
        el("span", { className: "end", textContent: "Mỗi ô là một block · bấm để xem một người" })),
      box,
      el("p", { className: "t-small c-tertiary", textContent: r.kvPool.typical <= 0 ? "Không còn bộ nhớ cho pool KV: không ai được phục vụ."
        : full ? `Hàng chờ: người ${served + 1}–${cfg.users} chờ tới khi có người xong và trả block.` : "Không ai phải chờ (điển hình)." }));
    onWidth(box, (w) => drawPool(box, w));

    content.replaceChildren(...[modelWarning(data, cfg.model), inputs(), stats, head, pool,
      el("p", { className: "t-small c-tertiary" }, icon("info", 14), ` ${WEIGHT_NOTE}`),
      excluded.length ? el("details", { className: "t-small c-tertiary" }, el("summary", { textContent: `${excluded.length} model không có trong danh sách: engine chưa mô hình hoá pool KV của vLLM cho chúng` }),
        el("ul", {}, ...excluded.map((x) => el("li", {}, el("code", { textContent: x.id }), `: ${x.error}`)))) : null].filter(Boolean) as Node[]);
    if (sel) show(sel, false);
  }

  // Weights | null block | users' KV | free blocks | outside gpu_memory_utilization, on the card's total memory.
  function memBar(): HTMLElement {
    const r = result!.r, unit = app.unit, h = data.hardware.find((x) => x.id === cfg.hw)!;
    const total = (h.fields.memory_gb.value as number) * 1e9;
    const pc = (b: number) => `${Math.max(0, (b / total) * 100)}%`;
    const blk = r.bytesPerBlock.typical, usedKv = r.allocation.length * r.blocksPerUser * blk;
    const w = Math.min(r.weights.typical, r.requestedBytes), poolFree = Math.max(0, r.kvPool.typical - usedKv - blk);
    const seg = (k: PartKey, cls: string, b: number, label: string, style = "") => el("button", { type: "button", className: `fb-seg ${cls}`, "data-inspect": "1",
      style: `position:relative;width:${pc(b)};height:100%;${style}`, title: `${label}: ${num1(b, unit)} ${unit}`, "aria-label": label, onclick: () => show(k) });
    return el("div", { style: "display:flex;height:40px;border-radius:8px;overflow:hidden;background:var(--bg-hover)", role: "img",
      "aria-label": `${h.fields.memory_gb.value} GB của ${shortHw(h)}` },
      seg("weights", "weights", w, "Trọng số"),
      seg("null", "", r.kvPool.typical > 0 ? blk : 0, "Null block", "background:var(--data-overhead)"),
      seg("pool", "kv", usedKv, "KV người dùng"),
      seg("free", "", poolFree, "Block trống", "background:var(--data-free)"),
      seg("reserve", "", total - r.requestedBytes, "Ngoài gpu_memory_utilization", "background:repeating-linear-gradient(135deg,transparent 0 5px,var(--border-default) 5px 6px)"));
  }

  // Block grid on a canvas (pools reach tens of thousands of blocks); colours come from the design tokens.
  let layout = { cell: 0, cols: 0, per: 1, cells: 0 };
  function drawPool(box: HTMLElement, w: number) {
    const r = result!.r, css = getComputedStyle(document.documentElement), tok = (n: string) => css.getPropertyValue(n).trim();
    const shades = [tok("--data-kv"), tok("--data-kv-2"), tok("--data-kv-3")];
    const MAXH = 360, n = r.totalBlocks.high + 1; // + null block
    const cell = Math.min(16, Math.max(3, Math.floor(Math.sqrt((w * MAXH) / n))));
    const cols = Math.max(1, Math.floor(w / cell));
    const per = Math.max(1, Math.ceil(n / (cols * Math.floor(MAXH / cell))));
    const cells = Math.ceil(n / per);
    layout = { cell, cols, per, cells };
    const h = Math.max(cell, Math.ceil(cells / cols) * cell), dpr = devicePixelRatio || 1;
    const c = el("canvas", { style: `width:${w}px;height:${h}px;display:block;cursor:pointer` });
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    const gap = cell >= 6 ? 2 : 1, used = r.allocation.length * r.blocksPerUser;
    const selUser = sel?.startsWith("u") ? Number(sel.slice(1)) : null;
    for (let k = 0; k < cells; k++) {
      const b = k * per - 1, x = (k % cols) * cell, y = Math.floor(k / cols) * cell, s = cell - gap;
      if (b < 0) { g.fillStyle = tok("--data-overhead"); g.fillRect(x, y, s, s); continue; }
      if (b < used) {
        const u = Math.floor(b / r.blocksPerUser);
        g.fillStyle = shades[u % 3];
        g.globalAlpha = selUser == null || u === selUser ? 1 : 0.35;
        g.fillRect(x, y, s, s);
        g.globalAlpha = 1;
      } else if (b < r.totalBlocks.typical) { g.fillStyle = tok("--border-default"); g.fillRect(x, y, s, s); }
      else { g.fillStyle = tok("--data-band"); g.globalAlpha = 0.3; g.fillRect(x, y, s, s); g.globalAlpha = 1; }
    }
    c.onclick = (e) => { const k = hit(e); if (k) show(k); };
    c.onmousemove = (e) => { const k = hit(e); c.title = !k ? "" : k.startsWith("u") ? userDetail(cfg, result!, Number(k.slice(1))).title : k === "null" ? "Null block" : k === "free" ? "Block trống" : "Chỉ có ở cận trên dải sai số"; };
    box.replaceChildren(c, ...(per > 1 ? [el("p", { className: "t-small c-tertiary", style: "margin-top:8px", textContent: `Pool lớn: mỗi ô = ${per} block.` })] : []));
  }
  function hit(e: MouseEvent): string | null {
    const r = result?.r;
    if (!r || Math.floor(e.offsetX / layout.cell) >= layout.cols) return null;
    const k = Math.floor(e.offsetY / layout.cell) * layout.cols + Math.floor(e.offsetX / layout.cell);
    if (k >= layout.cells) return null;
    const b = k * layout.per - 1;
    return b < 0 ? "null" : b < r.allocation.length * r.blocksPerUser ? `u${Math.floor(b / r.blocksPerUser)}` : b < r.totalBlocks.typical ? "free" : "blocks";
  }

  function show(key: string, redraw = true) {
    const s = result!;
    const user = key.startsWith("u") ? Number(key.slice(1)) : null;
    const d = user != null ? (s.r.allocation[user] ? userDetail(cfg, s, user) : null) : serveDetails(data, cfg, s, app.unit)[key as PartKey] ?? null;
    if (!d) return;
    const wasUser = sel?.startsWith("u") || user != null;
    sel = key;
    syncUrl();
    if (redraw && wasUser) render();
    app.inspect({ title: d.title, body: inspectorBody([d]), onClose: () => { const u = sel?.startsWith("u"); sel = null; syncUrl(); if (u) render(); } });
  }

  update();
}
