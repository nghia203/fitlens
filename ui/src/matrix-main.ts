import type { FitResult } from "../../engine/src/fit.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, UNVERIFIED, type Config, type Detail, type UiData, type Unit, renderWarning, warnTag } from "./fitbar.ts";
import { buildMatrix, gridInputs, SYMBOL, TITLE, VERDICT_LABEL, type Cell, type Matrix } from "./matrix.ts";
import { applyTheme, type ThemeName } from "./theme.ts";

const SVG = "http://www.w3.org/2000/svg";
const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
function svg(tag: string, attrs: Record<string, string | number>, text?: string) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text) e.textContent = text;
  return e;
}
const statusText = (s?: string) => (s === "provisional" ? UNVERIFIED : s === "verified" ? "đã xác minh" : s ?? "");
const ctxLabel = (n: number) => (n >= 1024 ? `${n / 1024}K` : String(n));

const worker = new Worker(new URL("./matrix-worker.js", import.meta.url), { type: "module" });
let reqId = 0;
function ask<T>(inputs?: unknown): Promise<T> {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    const on = (e: MessageEvent) => {
      if (e.data.id !== id) return;
      worker.removeEventListener("message", on);
      e.data.error ? reject(new Error(e.data.error)) : resolve(e.data);
    };
    worker.addEventListener("message", on);
    worker.postMessage({ id, inputs });
  });
}

const data: UiData = await (await fetch(new URL("./data.json", import.meta.url))).json();
const { kvDtypes } = await ask<{ kvDtypes: KvDtype[] }>();

const q = new URLSearchParams(location.search);
const pick = (key: string, ids: string[]) => (ids.includes(q.get(key) ?? "") ? q.get(key)! : ids[0]);
const cfg: Config = {
  model: pick("model", data.models.map((m) => m.id)),
  hw: pick("hw", data.hardware.map((h) => h.id)),
  quant: "", // unused by view 3: rows are quants
  kv: pick("kv", ["f16", ...kvDtypes]) as KvDtype,
  ctx: 0, // unused: columns are contexts
  seq: Number(q.get("seq")) > 0 ? Math.floor(Number(q.get("seq"))) : 1,
  ub: parseUb(q),
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
let sel: string | null = q.get("cell"); // "quant@ctx"
let matrix: Matrix | null = null;

document.title = `FitLens — ${TITLE}`;
$("title").textContent = TITLE;

function select(id: string, opts: { id: string; label: string }[], value: string, onChange: (v: string) => void) {
  const s = $(id) as HTMLSelectElement;
  s.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  s.onchange = () => onChange(s.value);
}
const tag = (status: string) => (status === "provisional" ? ` (${UNVERIFIED})` : "");
select("model", data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status) + warnTag(m) })), cfg.model, (v) => { cfg.model = v; update(); });
select("hw", data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status) })), cfg.hw, (v) => { cfg.hw = v; update(); });
select("kv", kvDtypes.map((k) => ({ id: k, label: k })), cfg.kv, (v) => { cfg.kv = v as KvDtype; update(); });
const seq = $("seq") as HTMLInputElement;
seq.value = String(cfg.seq);
seq.onchange = () => { if (Number(seq.value) >= 1) { cfg.seq = Math.floor(Number(seq.value)); update(); } };
const ub = $("ub") as HTMLInputElement;
ub.value = String(cfg.ub);
ub.onchange = () => { if (Number(ub.value) >= 1) { cfg.ub = Math.floor(Number(ub.value)); update(); } };
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ model: cfg.model, hw: cfg.hw, kv: cfg.kv, seq: String(cfg.seq), ub: String(cfg.ub), unit, theme });
  if (sel) p.set("cell", sel);
  history.replaceState(null, "", `?${p}`);
}

async function update() {
  renderWarning(data, cfg.model);
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  syncUrl();
  try {
    const { results } = await ask<{ results: FitResult[] }>(gridInputs(data, cfg));
    matrix = buildMatrix(data, cfg, results, unit);
    render(matrix);
  } catch (e) {
    $("grid").replaceChildren(el("p", { textContent: `Không tính được: ${(e as Error).message}` }));
  }
}

const key = (c: Cell) => `${c.quant}@${c.ctx}`;

function render(m: Matrix) {
  const cw = 104, ch = 52, lx = 90, ty = 28, W = lx + cw * m.contexts.length, H = ty + ch * m.quants.length;
  const s = svg("svg", { id: "gridsvg", viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Ma trận quant × context" });
  m.contexts.forEach((n, j) => s.append(svg("text", { x: lx + cw * j + cw / 2, y: 18, "text-anchor": "middle", class: "axis" }, ctxLabel(n))));
  m.cells.forEach((row, i) => {
    s.append(svg("text", { x: lx - 8, y: ty + ch * i + ch / 2 + 5, "text-anchor": "end", class: "axis" }, m.quants[i]));
    row.forEach((c, j) => {
      const x = lx + cw * j, y = ty + ch * i;
      const g = svg("g", { class: `cell${key(c) === sel ? " sel" : ""}`, "data-key": key(c), tabindex: 0, role: "button",
        "aria-label": `${c.quant}, context ${ctxLabel(c.ctx)}: ${VERDICT_LABEL[c.verdict]}, điển hình ${c.typical}${c.unverified ? `, ${UNVERIFIED}` : ""}` });
      g.append(svg("rect", { x: x + 2, y: y + 2, width: cw - 4, height: ch - 4, rx: 4, fill: `var(--c-${c.verdict})`, opacity: 0.22 }));
      g.append(svg("rect", { x: x + 2, y: y + 2, width: cw - 4, height: ch - 4, rx: 4, fill: "none", stroke: `var(--c-${c.verdict})`,
        "stroke-width": c.uncertain ? 3 : 1.5, "stroke-dasharray": c.uncertain ? "6 4" : "" }));
      g.append(svg("text", { x: x + 10, y: y + 22, class: "sym", style: `fill:var(--c-${c.verdict})` }, c.symbol));
      g.append(svg("text", { x: x + 30, y: y + 22, class: "val" }, c.typical));
      g.append(svg("text", { x: x + 10, y: y + 40, class: "sub" }, c.uncertain ? "không chắc" : c.verdict === "fits" ? "vừa" : "không vừa"));
      if (c.unverified) g.append(svg("text", { x: x + cw - 8, y: y + 40, "text-anchor": "end", class: "sub" }, "(?)"));
      g.append(svg("title", {}, `${VERDICT_LABEL[c.verdict]}\nTổng dùng ${c.range}`));
      g.addEventListener("click", () => show(c));
      g.addEventListener("keydown", (e) => { if ((e as KeyboardEvent).key === "Enter") show(c); });
      s.append(g);
    });
  });
  s.setAttribute("style", `max-width:${W}px`); // few columns must not scale up
  $("grid").replaceChildren(s);
  $("legend").replaceChildren(...(["fits", "tight", "no_fit"] as const).map((v) => el("li", {},
    el("span", { className: `sw sw-${v}`, textContent: SYMBOL[v] }), VERDICT_LABEL[v])),
    el("li", { className: "tip" }, `(?) = ${UNVERIFIED}: có đầu vào chưa xác minh. Số trong ô = tổng dùng điển hình; rê chuột để xem khoảng low–high.`));
  const found = sel && m.cells.flat().find((c) => key(c) === sel);
  if (found) show(found); else $("details").replaceChildren();
}

function show(c: Cell) {
  sel = key(c);
  syncUrl();
  for (const g of $("grid").querySelectorAll(".cell")) g.classList.toggle("sel", g.getAttribute("data-key") === sel);
  const parts = ["weights", "kv", "recurrent", "free"].map((p) => c.details[p]).filter((d): d is Detail => !!d);
  $("details").replaceChildren(
    el("h2", { textContent: `${c.quant} × ${ctxLabel(c.ctx)} token` }),
    el("p", { textContent: `${VERDICT_LABEL[c.verdict]}. Tổng dùng ${c.typical} (${c.range}); overhead/activation chưa được tính.` }),
    ...(c.unverified ? [el("p", { className: "unv", textContent: `Có đầu vào ${UNVERIFIED}.` })] : []),
    ...parts.flatMap((d) => [el("h3", { textContent: d.title }), el("p", {}, "Công thức: ", el("code", { textContent: d.formula })),
      ...(d.note ? [el("p", { textContent: d.note })] : []),
      el("table", {}, el("tbody", {}, ...d.inputs.map((i) => el("tr", {},
        el("td", {}, el("code", { textContent: i.name })), el("td", { textContent: i.value }),
        el("td", { className: i.status === "provisional" ? "unv" : "", textContent: statusText(i.status) }),
        el("td", {}, ...(i.sources ?? []).flatMap((src) => [
          el("a", { href: src.url, target: "_blank", rel: "noopener", textContent: src.title ?? src.url }),
          ` (lấy ngày ${src.retrieved_at})`, el("br")]), i.note ? el("small", { textContent: i.note }) : "")))))]),
  );
}

update();
