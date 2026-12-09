import type { KvDtype, Range } from "../../engine/src/memory.ts";
import { parseUb, clampContext, UNVERIFIED, type Detail, type UiData, type Unit, renderWarning, warnTag } from "./fitbar.ts";
import { experts, fmtSpan, isUnverified, KIND_LABEL, KIND_LETTER, layerDetails, layersInput, NO_RECURRENT, rowText, summary, TITLE, totalDetails,
  type Layer, type LayerConfig, type LayerKind, type LayersResult } from "./layers.ts";
import { applyTheme, themes, type ThemeName } from "./theme.ts";

const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
const statusText = (s?: string) => (s === "provisional" ? UNVERIFIED : s === "verified" ? "đã xác minh" : s ?? "");

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let reqId = 0;
function ask<T>(msg?: object): Promise<T> {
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
}

const data: UiData = await (await fetch(new URL("./data.json", import.meta.url))).json();
const { kvDtypes } = await ask<{ kvDtypes: KvDtype[] }>();

const q = new URLSearchParams(location.search);
const pick = (key: string, ids: string[]) => (ids.includes(q.get(key) ?? "") ? q.get(key)! : ids[0]);
const cfg: LayerConfig = {
  model: pick("model", data.models.map((m) => m.id)),
  quant: pick("quant", data.quants.map((x) => x.id)),
  kv: pick("kv", ["f16", ...kvDtypes]) as KvDtype,
  ctx: Number(q.get("ctx")) > 0 ? Math.floor(Number(q.get("ctx"))) : 8192,
  seq: Number(q.get("seq")) > 0 ? Math.floor(Number(q.get("seq"))) : 1,
  ub: parseUb(q),
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let ctxNote = "";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
// A layer index, or "weights" | "kv" | "recurrent" | "experts".
let sel: string | null = q.get("sel");
let result: LayersResult | null = null;

document.title = `FitLens — ${TITLE}`;
$("title").textContent = TITLE;

function select(id: string, opts: { id: string; label: string }[], value: string, onChange: (v: string) => void) {
  const s = $(id) as HTMLSelectElement;
  s.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  s.onchange = () => onChange(s.value);
}
const tag = (status: string) => (status === "provisional" ? ` (${UNVERIFIED})` : "");
select("model", data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status) + warnTag(m) })), cfg.model, (v) => { cfg.model = v; sel = null; update(); });
select("quant", data.quants.map((x) => ({ id: x.id, label: `${x.id} (${x.entry.value} bpw)` + tag(x.entry.status) })), cfg.quant, (v) => { cfg.quant = v; update(); });
select("kv", kvDtypes.map((k) => ({ id: k, label: k })), cfg.kv, (v) => { cfg.kv = v as KvDtype; update(); });
for (const k of ["ctx", "seq", "ub"] as const) {
  const i = $(k) as HTMLInputElement;
  i.value = String(cfg[k]);
  i.onchange = () => { if (Number(i.value) >= 1) { cfg[k] = Math.floor(Number(i.value)); update(); } };
}
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ ...cfg, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), unit, theme });
  if (sel != null) p.set("sel", sel);
  history.replaceState(null, "", `?${p}`);
}

async function update() {
  renderWarning(data, cfg.model);
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  ctxNote = clampContext(data, cfg);
  ($("ctx") as HTMLInputElement).value = String(cfg.ctx);
  syncUrl();
  try {
    result = (await ask<{ layers: LayersResult }>({ layers: layersInput(data, cfg) })).layers;
    $("summary").textContent = summary(result, unit, isUnverified(data, cfg)) + ctxNote;
    render();
  } catch (e) {
    result = null;
    $("summary").textContent = `Không tính được: ${(e as Error).message}`;
    $("view").hidden = true;
    $("details").replaceChildren();
  }
}

const ROW = 20;
const KIND_COLOR = { full: "kv", sliding: "sliding", linear: "recurrent", ffn: "weights" } as const;

function context(id: string, height: (w: number) => number) {
  const c = $(id) as HTMLCanvasElement;
  const w = c.clientWidth, h = height(w), r = devicePixelRatio || 1;
  c.style.height = `${h}px`;
  c.width = Math.round(w * r);
  c.height = Math.round(h * r);
  const g = c.getContext("2d")!;
  g.scale(r, r);
  return { g, w };
}

// Colour plus pattern plus letter: sliding is hatched, linear is dotted.
function marker(g: CanvasRenderingContext2D, kind: LayerKind, x: number, y: number, w: number, h: number) {
  const t = themes[theme];
  g.save();
  g.beginPath();
  g.rect(x, y, w, h);
  g.clip();
  g.fillStyle = t[KIND_COLOR[kind]];
  g.fillRect(x, y, w, h);
  g.strokeStyle = g.fillStyle = t.bg;
  g.lineWidth = 2;
  if (kind === "sliding") for (let k = -h; k < w; k += 7) { g.beginPath(); g.moveTo(x + k, y + h); g.lineTo(x + k + h, y); g.stroke(); }
  if (kind === "linear") for (let k = 3; k < w; k += 7) for (let j = 3; j < h; j += 7) g.fillRect(x + k, y + j, 2, 2);
  g.restore();
}

function drawLayers(layers: Layer[]) {
  const t = themes[theme];
  const { g, w } = context("layers", () => layers.length * ROW);
  const bx = 100, bw = Math.max(40, w - bx - 330);
  g.font = "12px system-ui, sans-serif";
  g.textBaseline = "middle";
  for (const l of layers) {
    const y = l.index * ROW, mid = y + ROW / 2;
    g.fillStyle = t.fg;
    g.fillText(`L${l.index}`, 4, mid);
    marker(g, l.kind, 36, y + 2, 56, ROW - 4);
    g.fillStyle = t.bg;
    g.fillRect(56, y + 3, 16, ROW - 6);
    g.fillStyle = t.fg;
    g.fillText(KIND_LETTER[l.kind], 60, mid);
    const v: Range | null = l.kind === "linear" ? l.recurrent : l.kv;
    if (v) {
      const px = (b: number) => (b / result!.max) * bw;
      g.fillStyle = l.kind === "linear" ? t.recurrent : t.kv;
      g.fillRect(bx, y + 4, Math.max(1, px(v.typical)), ROW - 8);
      // Faded error band from low to high.
      g.globalAlpha = 0.25;
      g.fillStyle = t.band;
      g.fillRect(bx + px(v.low), y + 2, px(v.high) - px(v.low), ROW - 4);
      g.globalAlpha = 1;
    }
    g.fillStyle = t.fg;
    g.fillText(rowText(l, unit), bx + bw + 8, mid, w - bx - bw - 10);
    if (sel === String(l.index)) {
      g.strokeStyle = t.fg;
      g.lineWidth = 2;
      g.strokeRect(1, y + 1, w - 2, ROW - 2);
    }
  }
}

function drawExperts(total: number, perToken: number | null) {
  const t = themes[theme], cell = 14;
  const { g, w } = context("experts", (w) => Math.ceil(total / Math.floor(w / cell)) * cell);
  const cols = Math.floor(w / cell);
  g.strokeStyle = g.fillStyle = t.weights;
  for (let k = 0; k < total; k++) {
    const x = (k % cols) * cell + 2, y = Math.floor(k / cols) * cell + 2;
    if (k < (perToken ?? 0)) g.fillRect(x, y, cell - 4, cell - 4);
    else g.strokeRect(x + 0.5, y + 0.5, cell - 5, cell - 5);
  }
}

function render() {
  const r = result!;
  $("view").hidden = false;
  if (sel != null && /^\d+$/.test(sel) && Number(sel) >= r.layers.length) sel = null;
  const totals = [["weights", "Trọng số (tổng model)", r.weights], ["kv", "KV cache (tổng)", r.kv], ["recurrent", "Trạng thái hồi quy (tổng)", r.recurrent]] as const;
  $("totals").replaceChildren(...totals.map(([key, label, v]) => el("li", {},
    el("button", { className: "legend", onclick: () => show(key) }, el("span", { className: `sw sw-${key}` }), `${label}: ${v ? fmtSpan(v, unit) : NO_RECURRENT}`))));
  const kinds = [...new Set(r.layers.map((l) => l.kind))];
  $("legend").replaceChildren(...kinds.map((k) => {
    const c = el("canvas", { width: 28, height: 14 });
    marker(c.getContext("2d")!, k, 0, 0, 28, 14);
    return el("li", {}, el("button", { className: "legend", onclick: () => show(String(r.layers.find((l) => l.kind === k)!.index)) },
      c, ` ${KIND_LETTER[k]} = ${KIND_LABEL[k]}`));
  }), el("li", { className: "tip" }, "Mỗi dải là một layer, từ trên xuống. Thanh: bộ nhớ riêng của layer (KV cache hoặc trạng thái hồi quy, chung một thang), dải mờ = khoảng sai số. Trọng số theo layer chưa có."));
  const ex = experts(data, cfg);
  $("moe").hidden = !ex;
  drawLayers(r.layers);
  if (ex) {
    $("moetext").textContent = ex.detail.title;
    drawExperts(ex.total, ex.perToken);
  }
  if (sel != null) show(sel); else $("details").replaceChildren();
}

function section(d: Detail): Node[] {
  const rows = d.inputs.map((i) => el("tr", {},
    el("td", {}, el("code", { textContent: i.name })),
    el("td", { textContent: i.value }),
    el("td", { className: i.status === "provisional" ? "unv" : "", textContent: statusText(i.status) }),
    el("td", {}, ...(i.sources ?? []).flatMap((src) => [
      el("a", { href: src.url, target: "_blank", rel: "noopener", textContent: src.title ?? src.url }),
      ` (lấy ngày ${src.retrieved_at})`, el("br")]),
      i.note ? el("small", { textContent: i.note }) : "")));
  return [el("h2", { textContent: d.title }), el("p", {}, "Công thức: ", el("code", { textContent: d.formula })),
    ...(d.note ? [el("p", { textContent: d.note })] : []),
    el("table", {}, el("thead", {}, el("tr", {}, ...["Đầu vào", "Giá trị", "Trạng thái", "Nguồn"].map((h) => el("th", { textContent: h })))),
      el("tbody", {}, ...rows))];
}

function show(key: string) {
  const r = result!;
  const layer = /^\d+$/.test(key) ? r.layers[Number(key)] : undefined;
  const totals = totalDetails(data, cfg, r, unit);
  const ex = experts(data, cfg);
  const details = layer ? layerDetails(data, cfg, r, layer.index, unit)
    : key === "experts" ? (ex ? [ex.detail] : [])
    : key in totals ? [totals[key as keyof typeof totals]] : [];
  sel = details.length ? key : null;
  syncUrl();
  drawLayers(r.layers);
  const c = $("layers");
  const at = layer?.index ?? 0;
  c.setAttribute("aria-valuemax", String(r.layers.length - 1));
  c.setAttribute("aria-valuenow", String(at));
  c.setAttribute("aria-valuetext", `Layer ${at}, ${KIND_LABEL[r.layers[at].kind]}, ${rowText(r.layers[at], unit)}`);
  $("details").replaceChildren(...(layer ? [el("p", { textContent: `Layer ${layer.index}: ${KIND_LABEL[layer.kind]}` })] : []), ...details.flatMap(section));
}

const layerCanvas = $("layers");
layerCanvas.onclick = (e) => {
  const i = Math.floor((e as MouseEvent).offsetY / ROW);
  if (result?.layers[i]) show(String(i));
};
layerCanvas.onkeydown = (e) => {
  if (!result) return;
  const last = result.layers.length - 1;
  const cur = sel != null && /^\d+$/.test(sel) ? Number(sel) : null;
  const next = e.key === "ArrowDown" || e.key === "ArrowRight" ? (cur == null ? 0 : cur + 1)
    : e.key === "ArrowUp" || e.key === "ArrowLeft" ? (cur ?? 0) - 1
    : e.key === "Home" ? 0 : e.key === "End" ? last : e.key === "Enter" || e.key === " " ? cur ?? 0 : null;
  if (next == null) return;
  e.preventDefault();
  const i = Math.min(last, Math.max(0, next));
  show(String(i));
  const box = $("scroll");
  if (i * ROW < box.scrollTop) box.scrollTop = i * ROW;
  else if ((i + 1) * ROW > box.scrollTop + box.clientHeight) box.scrollTop = (i + 1) * ROW - box.clientHeight;
};
$("experts").onclick = () => show("experts");
$("experts").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show("experts"); } };
addEventListener("resize", () => { if (result) render(); });

update();
