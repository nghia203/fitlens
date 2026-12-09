import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, clampContext, UNVERIFIED, type Detail, type UiData, type Unit, renderWarning, warnTag } from "./fitbar.ts";
import { cellDetails, cellText, gridInput, summary, TITLE, type GridConfig, type GridResult, type PartKey } from "./gpugrid.ts";
import { applyTheme, type ThemeName } from "./theme.ts";

const SVG = "http://www.w3.org/2000/svg";
const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
function svg(tag: string, attrs: Record<string, string | number>) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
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
const hwIds = data.hardware.map((h) => h.id);
const parseList = (s: string | null) => {
  const xs = (s ?? "").split(",").filter((x) => x.trim() !== "").map(Number);
  return xs.length && xs.every((x) => x >= 0) ? xs : null;
};
const gpus = (q.get("gpus") ?? "").split(",").filter((id) => hwIds.includes(id));
const cfg: GridConfig = {
  model: pick("model", data.models.map((m) => m.id)),
  quant: pick("quant", data.quants.map((x) => x.id)),
  kv: pick("kv", ["f16", ...kvDtypes]) as KvDtype,
  ctx: Number(q.get("ctx")) > 0 ? Math.floor(Number(q.get("ctx"))) : 8192,
  seq: Number(q.get("seq")) > 0 ? Math.floor(Number(q.get("seq"))) : 1,
  ub: parseUb(q),
  gpus: gpus.length ? gpus : [hwIds[0]],
  ts: parseList(q.get("ts")),
  // llama.cpp convention: any ngl above n_layer offloads every layer and the output.
  ngl: Number(q.get("ngl")) >= 0 && q.get("ngl") !== null && q.get("ngl") !== "" ? Math.floor(Number(q.get("ngl"))) : 999,
  ram: Number(q.get("ram")) > 0 ? Number(q.get("ram")) : null,
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let ctxNote = "";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
// "<cell index>.<part>", e.g. "1.kv"
let sel: string | null = q.get("sel");
let result: GridResult | null = null;

document.title = `FitLens — ${TITLE}`;
$("title").textContent = TITLE;

const tag = (status: string) => (status === "provisional" ? ` (${UNVERIFIED})` : "");
function fill(s: HTMLSelectElement, opts: { id: string; label: string }[], value: string, onChange: (v: string) => void) {
  s.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  s.onchange = () => onChange(s.value);
}
const select = (id: string, opts: { id: string; label: string }[], value: string, onChange: (v: string) => void) =>
  fill($(id) as HTMLSelectElement, opts, value, onChange);
select("model", data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status) + warnTag(m) })), cfg.model, (v) => { cfg.model = v; sel = null; update(); });
select("quant", data.quants.map((x) => ({ id: x.id, label: `${x.id} (${x.entry.value} bpw)` + tag(x.entry.status) })), cfg.quant, (v) => { cfg.quant = v; update(); });
select("kv", kvDtypes.map((k) => ({ id: k, label: k })), cfg.kv, (v) => { cfg.kv = v as KvDtype; update(); });
for (const k of ["ctx", "seq", "ub"] as const) {
  const i = $(k) as HTMLInputElement;
  i.value = String(cfg[k]);
  i.onchange = () => { if (Number(i.value) >= 1) { cfg[k] = Math.floor(Number(i.value)); update(); } };
}
const ngl = $("ngl") as HTMLInputElement;
ngl.value = String(cfg.ngl);
ngl.onchange = () => { if (ngl.value !== "" && Number(ngl.value) >= 0) { cfg.ngl = Math.floor(Number(ngl.value)); update(); } };
const ts = $("ts") as HTMLInputElement;
ts.value = cfg.ts?.join(",") ?? "";
ts.onchange = () => { cfg.ts = parseList(ts.value); update(); };
const ram = $("ram") as HTMLInputElement;
ram.value = cfg.ram == null ? "" : String(cfg.ram);
ram.onchange = () => { cfg.ram = Number(ram.value) > 0 ? Number(ram.value) : null; update(); };
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };
$("addgpu").onclick = () => { cfg.gpus.push(cfg.gpus[cfg.gpus.length - 1]); cfg.ts = null; drawGpus(); update(); };

const hwOpts = data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status) }));
function drawGpus() {
  ts.value = cfg.ts?.join(",") ?? "";
  $("gpus").replaceChildren(...cfg.gpus.map((id, k) => {
    const s = el("select", { ariaLabel: `GPU ${k}` });
    fill(s, hwOpts, id, (v) => { cfg.gpus[k] = v; update(); });
    const rm = el("button", { type: "button", textContent: "Bỏ", ariaLabel: `Bỏ GPU ${k}`, disabled: cfg.gpus.length === 1,
      onclick: () => { cfg.gpus.splice(k, 1); cfg.ts = null; sel = null; drawGpus(); update(); } });
    return el("label", {}, `GPU ${k}`, el("span", {}, s, " ", rm));
  }));
}
drawGpus();

function syncUrl() {
  const p = new URLSearchParams({ model: cfg.model, quant: cfg.quant, kv: cfg.kv, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub),
    gpus: cfg.gpus.join(","), ngl: String(cfg.ngl), unit, theme });
  if (cfg.ts) p.set("ts", cfg.ts.join(","));
  if (cfg.ram != null) p.set("ram", String(cfg.ram));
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
  const tsNote = cfg.ts && cfg.ts.length !== cfg.gpus.length ? ` — tỉ lệ chia cần ${cfg.gpus.length} số, đang dùng dung lượng từng GPU` : "";
  syncUrl();
  try {
    result = (await ask<{ grid: GridResult }>({ grid: gridInput(data, cfg) })).grid;
    $("summary").textContent = summary(data, cfg, result, unit) + ctxNote + tsNote;
    render();
  } catch (e) {
    result = null;
    $("summary").textContent = `Không tính được: ${(e as Error).message}`;
    $("view").hidden = true;
    $("details").replaceChildren();
  }
}

// Capacity outline, weights then KV then recurrent from the left, faded band from known.low to known.high.
function bar(i: number): SVGElement {
  const r = result!, c = r.cells[i], W = 1000, H = 28;
  const x = (b: number) => (b / r.scaleMax) * W;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
    "aria-label": (({ weights, kv, capacity }) => `Trọng số ${weights}, KV ${kv}, dung lượng ${capacity}`)(cellText(data, cfg, c, unit)) });
  if (c.capacity != null) s.append(svg("rect", { x: 1, y: 1, width: x(c.capacity) - 2, height: H - 2, fill: "none", stroke: "var(--c-freeStroke)", "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke" }));
  const w0 = c.weights?.typical ?? 0;
  if (w0) s.append(svg("rect", { x: 0, y: 5, width: x(w0), height: H - 10, fill: "var(--c-weights)" }));
  s.append(svg("rect", { x: x(w0), y: 5, width: x(c.kv.typical), height: H - 10, fill: "var(--c-kv)" }));
  if (c.recurrent) s.append(svg("rect", { x: x(w0 + c.kv.typical), y: 5, width: x(c.recurrent.typical), height: H - 10, fill: "var(--c-recurrent)" }));
  s.append(svg("rect", { x: x(c.known.low), y: 2, width: x(c.known.high) - x(c.known.low), height: H - 4, fill: "var(--c-band)", opacity: 0.25 }));
  return s;
}

function render() {
  const r = result!;
  $("view").hidden = false;
  if (sel && !r.cells[Number(sel.split(".")[0])]) sel = null;
  $("legend").replaceChildren(...([["weights", r.cells.every((c) => c.weights) ? "Trọng số" : "Trọng số: chưa có theo thiết bị, không vẽ"], ["kv", "KV cache"], ["recurrent", "Trạng thái hồi quy"],
    ["overhead", "Overhead: chưa mô hình hoá, không vẽ"], ["free", "Dung lượng thiết bị (khung)"]] as const)
    .map(([k, label]) => el("li", {}, el("span", { className: `sw sw-${k}` }), label)));
  // GPUs first, CPU last: the engine returns CPU first.
  const order = [...r.cells.keys()].filter((i) => r.cells[i].device !== "cpu").concat(r.cells.findIndex((c) => c.device === "cpu"));
  $("grid").replaceChildren(...order.map((i) => {
    const t = cellText(data, cfg, r.cells[i], unit);
    const part = (key: PartKey, text: string) => el("button", { type: "button", className: "part", textContent: text,
      onclick: () => show(`${i}.${key}`) }) as HTMLButtonElement;
    const rows: [PartKey, string, string][] = [["layers", "Layer", t.layers], ["weights", "Trọng số", t.weights], ["kv", "KV cache", t.kv],
      ...(t.recurrent ? [["recurrent", "Hồi quy", t.recurrent] as [PartKey, string, string]] : []),
      ["overhead", "Overhead", t.overhead], ["capacity", "Dung lượng", t.capacity]];
    return el("section", { className: "cell", ariaLabel: t.name }, el("h2", { textContent: t.name }), bar(i),
      el("dl", {}, ...rows.flatMap(([k, dt, dd]) => [el("dt", { textContent: dt }), el("dd", {}, part(k, dd))])),
      el("p", { className: `v v-${r.cells[i].verdict}` }, part("capacity", t.verdict)));
  }));
  if (sel) show(sel); else $("details").replaceChildren();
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
  const [i, part] = key.split(".");
  const r = result!;
  if (!r.cells[Number(i)]) return;
  const d = cellDetails(data, cfg, r, Number(i), unit)[part as PartKey];
  sel = d ? key : null;
  syncUrl();
  $("details").replaceChildren(...(d ? section(d) : []));
}

update();
