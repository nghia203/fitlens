import { clampContext, fitInput, fmt, UNVERIFIED, warnTag, type Detail, type UiData, type Unit } from "./fitbar.ts";
import type { CurveResult } from "./curve.ts";
import { rooflineInput, type Roofline } from "./roofline.ts";
import {
  addConfig, asConfig, buildColumn, configParams, diffKeys, KEY_LABEL, KEYS, MAX_CONFIGS, parseConfigs, rows, sharedScale, TITLE,
  type Column, type CompareConfig, type DetailKey,
} from "./compare.ts";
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
const tag = (status: string) => (status === "provisional" ? ` (${UNVERIFIED})` : "");

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let reqId = 0;
function ask<T>(msg: object): Promise<T> {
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
const q = new URLSearchParams(location.search);
let { configs, pin } = parseConfigs(q, data);
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
let selected = q.get("part"); // "<column>:<DetailKey>"
let cols: (Column | string)[] = []; // a string = why that column could not be computed

document.title = `FitLens — ${TITLE}`;
$("title").textContent = TITLE;
$("add").onclick = () => { configs = addConfig(configs, pin); update(); };
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams([...configParams(configs, pin), ["unit", unit], ["theme", theme]]);
  if (selected) p.set("part", selected);
  history.replaceState(null, "", `?${p}`);
}

async function compute(c: CompareConfig): Promise<Column | string> {
  try {
    const m = data.models.find((x) => x.id === c.model)!;
    const modelMax = m.fields.max_context?.value as number | undefined;
    if (!modelMax) throw new Error("hồ sơ model chưa có max_context");
    const [{ curve }, { roofline }] = await Promise.all([
      ask<{ curve: CurveResult }>({ curve: { input: fitInput(data, asConfig(c)), modelMax } }),
      ask<{ roofline: Roofline }>({ roofline: rooflineInput(data, c) }),
    ]);
    return buildColumn(data, c, curve, roofline, unit);
  } catch (e) {
    return `Không tính được: ${(e as Error).message}`;
  }
}

async function update() {
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  ($("add") as HTMLButtonElement).disabled = configs.length >= MAX_CONFIGS;
  $("add").textContent = configs.length >= MAX_CONFIGS ? `Thêm cấu hình (tối đa ${MAX_CONFIGS})` : "Thêm cấu hình (bản sao cấu hình ghim)";
  const notes = configs.map((c) => clampContext(data, c));
  syncUrl();
  cols = await Promise.all(configs.map(compute));
  render(notes);
}

function render(notes: string[]) {
  const ok = cols.filter((c): c is Column => typeof c !== "string");
  const scale = ok.length ? sharedScale(ok) : { bytes: 1, tps: 1 };
  const pinned = cols[pin];
  $("cols").replaceChildren(...configs.map((c, i) => column(c, i, cols[i], typeof pinned === "string" ? null : pinned, scale, notes[i])));
  const [ci, key] = (selected ?? "").split(":");
  if (selected && typeof cols[Number(ci)] !== "string" && cols[Number(ci)]) show(Number(ci), key as DetailKey);
}

function clickable(e: Element, i: number, key: DetailKey, label: string) {
  e.setAttribute("tabindex", "0");
  e.setAttribute("role", "button");
  e.setAttribute("data-part", `${i}:${key}`);
  e.setAttribute("aria-label", label);
  e.classList.add("seg");
  e.append(svg("title", {}, label));
  e.addEventListener("click", () => show(i, key));
  e.addEventListener("keydown", (ev) => { if ((ev as KeyboardEvent).key === "Enter") show(i, key); });
  return e;
}

function ctxInput(v: number): HTMLInputElement {
  return Object.assign(document.createElement("input"), { type: "number", min: "1", step: "1", value: String(v) });
}
function selectOf(opts: { id: string; label: string }[], value: string): HTMLSelectElement {
  const s = document.createElement("select");
  s.append(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  return s;
}

function controls(c: CompareConfig, i: number) {
  const diff = i === pin ? [] : diffKeys(c, configs[pin]);
  const set = (k: keyof CompareConfig, v: string) => { (c as unknown as Record<string, string | number>)[k] = k === "ctx" ? Math.floor(Number(v)) : v; update(); };
  const opts: Record<Exclude<keyof CompareConfig, "ctx">, { id: string; label: string }[]> = {
    model: data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status) + warnTag(m) })),
    hw: data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status) })),
    quant: data.quants.map((x) => ({ id: x.id, label: `${x.id} (${x.entry.value} bpw)` + tag(x.entry.status) })),
  };
  const labels = KEYS.map((k): HTMLLabelElement => {
    const input = k === "ctx" ? ctxInput(c.ctx) : selectOf(opts[k], c[k]);
    input.onchange = () => { if (k !== "ctx" || Number(input.value) >= 1) set(k, input.value); };
    const cls = diff.includes(k) ? "diff" : "";
    return el("label", { className: cls }, `${KEY_LABEL[k]}${diff.includes(k) ? " — khác cấu hình ghim" : ""}`, input);
  });
  const form = el("form", {}, ...labels);
  form.onsubmit = () => false;
  return form;
}

function column(c: CompareConfig, i: number, col: Column | string, pinned: Column | null, scale: { bytes: number; tps: number }, note: string) {
  const isPin = i === pin;
  const head = el("div", {},
    el("strong", { textContent: `Cấu hình ${i + 1}${isPin ? " (đang ghim)" : ""}` }), " ",
    el("button", { type: "button", textContent: isPin ? "Đang ghim" : "Ghim", disabled: isPin, onclick: () => { pin = i; update(); } }), " ",
    ...(configs.length > 1 ? [el("button", { type: "button", textContent: "Bỏ", onclick: () => {
      configs = configs.filter((_, k) => k !== i);
      pin = pin === i ? 0 : pin > i ? pin - 1 : pin;
      selected = null;
      update();
    } })] : []));
  const warning = data.models.find((m) => m.id === c.model)?.warning;
  const box = el("section", { className: `col${isPin ? " pinned" : ""}`, ariaLabel: `Cấu hình ${i + 1}` }, head, controls(c, i),
    ...(warning ? [el("p", { className: "unv", role: "alert", textContent: `⚠ Cảnh báo: ${warning}` })] : []));
  if (typeof col === "string") { box.append(el("p", { textContent: col })); return box; }

  const v = col.view;
  const verdict = el("p", { className: "verdict", textContent: v.verdictText + (col.unverified ? ` — dùng dữ liệu ${UNVERIFIED}` : "") + note });
  verdict.dataset.verdict = v.verdict;

  // VRAM bar on the shared bytes scale.
  const W = 400, H = 44, top = 18, x = (b: number) => (b / scale.bytes) * W;
  const bar = svg("svg", { viewBox: `0 0 ${W} ${H + 22}`, role: "img", "aria-label": "Thanh bộ nhớ xếp chồng, cùng thang với các cấu hình khác" });
  for (const seg of v.segments) {
    bar.append(clickable(svg("rect", { x: x(seg.from), y: top, width: Math.max(0, x(seg.to) - x(seg.from)), height: H - top,
      fill: `var(--c-${seg.part})`, stroke: seg.part === "free" ? "var(--c-freeStroke)" : "none", "stroke-dasharray": seg.part === "free" ? "4 3" : "" }),
      i, `mem.${seg.part}` as DetailKey, `${seg.label}: ${seg.text}`));
  }
  bar.append(svg("rect", { x: x(v.band.low), y: top - 5, width: x(v.band.high) - x(v.band.low), height: H - top + 10, fill: "var(--c-band)", opacity: 0.15, "pointer-events": "none" }),
    svg("line", { x1: x(v.capacity), x2: x(v.capacity), y1: 2, y2: H + 4, stroke: "var(--c-capacity)", "stroke-width": 2 }));
  const anchor = x(v.capacity) > W - 140 ? "end" : "start";
  bar.append(svg("text", { x: x(v.capacity) + (anchor === "end" ? -4 : 4), y: 12, "text-anchor": anchor }, `Dung lượng ${fmt(v.capacity, unit)}`),
    svg("text", { x: 0, y: H + 18 }, `0 – ${fmt(scale.bytes, unit)} (chung)`));

  // Speed on the shared token/s scale: prediction as a bar, ceiling as a dashed marker, low–high as a faded band.
  const r = col.roof, xs = (t: number) => (t / scale.tps) * W, SH = 46;
  const speed = svg("svg", { viewBox: `0 0 ${W} ${SH + 22}`, role: "img", "aria-label": "Tốc độ decode, cùng thang với các cấu hình khác" });
  if (r.predicted) {
    speed.append(clickable(svg("rect", { x: 0, y: 8, width: xs(r.predicted.typical), height: 22, fill: "var(--c-fg)", opacity: 0.75 }),
      i, "speed.predicted", `Dự đoán: ${r.predicted.typical.toFixed(1)} token/s`),
    svg("rect", { x: xs(r.predicted.low), y: 4, width: xs(r.predicted.high) - xs(r.predicted.low), height: 30, fill: "var(--c-band)", opacity: 0.2, "pointer-events": "none" }));
  } // no fit: only the ceiling is drawn; the row below says so in words
  speed.append(svg("rect", { x: xs(r.upper.low), y: 36, width: xs(r.upper.high) - xs(r.upper.low), height: 8, fill: "var(--c-band)", opacity: 0.2, "pointer-events": "none" }),
    clickable(svg("line", { x1: xs(r.upper.typical), x2: xs(r.upper.typical), y1: 2, y2: SH, stroke: "var(--c-capacity)", "stroke-width": 3, "stroke-dasharray": "6 3" }),
      i, "speed.upper", `Trần băng thông: ${r.upper.typical.toFixed(1)} token/s`),
    svg("text", { x: 0, y: SH + 18 }, `0 – ${scale.tps.toFixed(0)} token/s (chung)`));

  const list = el("dl", {}, ...rows(col, pinned ?? col, unit, isPin || !pinned).flatMap((row) => [
    el("dt", {}, el("button", { type: "button", textContent: row.label, onclick: () => show(i, row.key) })),
    el("dd", {}, row.value, ...(row.delta ? [el("span", { className: "delta", textContent: row.delta })] : [])),
  ]));
  const cav = el("details", {}, el("summary", { textContent: "Nguồn và độ tin cậy của tốc độ" }), ...col.caveats.map((t) => el("small", { textContent: t })));
  box.append(verdict, el("div", { textContent: "Bộ nhớ" }), bar, el("div", { textContent: "Tốc độ decode tại context đang xét" }), speed, list, cav);
  return box;
}

function show(i: number, key: DetailKey) {
  const col = cols[i];
  if (typeof col === "string" || !col) return;
  selected = `${i}:${key}`;
  syncUrl();
  const d: Detail = col.details[key];
  const tr = d.inputs.map((inp) => el("tr", {},
    el("td", {}, el("code", { textContent: inp.name })),
    el("td", { textContent: inp.value }),
    el("td", { className: inp.status === "provisional" ? "unv" : "", textContent: statusText(inp.status) }),
    el("td", {}, ...(inp.sources ?? []).flatMap((src) => [
      el("a", { href: src.url, target: "_blank", rel: "noopener", textContent: src.title ?? src.url }),
      ` (lấy ngày ${src.retrieved_at})`, el("br")]),
      inp.note ? el("small", { textContent: inp.note }) : "")));
  $("details").replaceChildren(
    el("h2", { textContent: `Cấu hình ${i + 1}: ${d.title}` }),
    el("p", {}, "Công thức: ", el("code", { textContent: d.formula })),
    ...(d.note ? [el("p", { textContent: d.note })] : []),
    ...(tr.length ? [el("table", {}, el("thead", {}, el("tr", {}, ...["Đầu vào", "Giá trị", "Trạng thái", "Nguồn"].map((h) => el("th", { textContent: h })))),
      el("tbody", {}, ...tr))] : []),
  );
  for (const e of document.querySelectorAll(".seg")) e.classList.toggle("sel", e.getAttribute("data-part") === selected);
}

update();
