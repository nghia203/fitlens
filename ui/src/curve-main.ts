import type { KvDtype } from "../../engine/src/memory.ts";
import { clampContext, buildView, fitInput, fmt, UNVERIFIED, type Config, type Detail, type UiData, type Unit, type View, renderWarning, warnTag } from "./fitbar.ts";
import { TITLE, type CurveResult } from "./curve.ts";
import { applyTheme, type Part, type ThemeName } from "./theme.ts";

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
const tok = (n: number) => (n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));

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
const cfg: Config = {
  model: pick("model", data.models.map((m) => m.id)),
  hw: pick("hw", data.hardware.map((h) => h.id)),
  quant: pick("quant", data.quants.map((x) => x.id)),
  kv: pick("kv", ["f16", ...kvDtypes]) as KvDtype,
  ctx: Number(q.get("ctx")) > 0 ? Math.floor(Number(q.get("ctx"))) : 8192,
  seq: Number(q.get("seq")) > 0 ? Math.floor(Number(q.get("seq"))) : 1,
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let ctxNote = "";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
let selected: Part | null = (q.get("part") as Part) || null;
let last: { view: View } | null = null;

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
select("quant", data.quants.map((x) => ({ id: x.id, label: `${x.id} (${x.entry.value} bpw)` + tag(x.entry.status) })), cfg.quant, (v) => { cfg.quant = v; update(); });
select("kv", kvDtypes.map((k) => ({ id: k, label: k })), cfg.kv, (v) => { cfg.kv = v as KvDtype; update(); });
for (const k of ["ctx", "seq"] as const) {
  const i = $(k) as HTMLInputElement;
  i.value = String(cfg[k]);
  i.onchange = () => { if (Number(i.value) >= 1) { cfg[k] = Math.floor(Number(i.value)); update(); } };
}
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ ...cfg, ctx: String(cfg.ctx), seq: String(cfg.seq), unit, theme });
  if (selected) p.set("part", selected);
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
    const m = data.models.find((x) => x.id === cfg.model)!;
    const modelMax = m.fields.max_context?.value as number | undefined;
    if (!modelMax) throw new Error("hồ sơ model chưa có max_context");
    const { curve } = await ask<{ curve: CurveResult }>({ curve: { input: fitInput(data, cfg), modelMax } });
    last = { view: buildView(data, cfg, curve.at, unit) };
    render(curve, last.view);
  } catch (e) {
    $("verdict").textContent = `Không tính được: ${(e as Error).message}`;
    $("verdict").dataset.verdict = "";
    $("bar").replaceChildren();
  }
}

function render(c: CurveResult, v: View) {
  const { max, points, xMax } = c;
  const verdict = max.low == null ? "no_fit" : max.capped ? "fits" : "tight";
  $("verdict").dataset.verdict = verdict;
  $("verdict").textContent = (max.low == null ? "Không vừa ngay cả với 1 token context"
    : max.capped ? `Vừa đủ cho toàn bộ context của model (${tok(max.modelMax)} token) — bộ nhớ không phải giới hạn`
    : `Context tối đa: khoảng ${tok(max.typical!)} token (${max.high == null ? "cận trên của dải sai số đã không vừa" : `từ ${tok(max.high)}`} đến ${tok(max.low)} token theo dải sai số)`)
    + (v.unverified ? ` — dùng dữ liệu ${UNVERIFIED}` : "") + ctxNote;

  const W = 800, H = 380, L = 84, R = 16, T = 16, B = 40;
  const yMax = Math.max(v.capacity, points[points.length - 1].used.high) * 1.05;
  const x = (c: number) => L + (c / xMax) * (W - L - R);
  const y = (b: number) => H - B - (b / yMax) * (H - T - B);
  const s = $("bar");
  s.setAttribute("viewBox", `0 0 ${W} ${H}`);
  s.replaceChildren();
  // Axes and ticks.
  s.append(svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: "var(--c-muted)" }),
    svg("line", { x1: L, x2: L, y1: T, y2: H - B, stroke: "var(--c-muted)" }));
  for (let k = 0; k <= 4; k++) {
    s.append(svg("text", { x: x((xMax * k) / 4), y: H - B + 16, "text-anchor": "middle", class: "cap" }, tok(Math.round((xMax * k) / 4))));
    s.append(svg("text", { x: L - 6, y: y((yMax * k) / 4) + 4, "text-anchor": "end", class: "cap" }, fmt((yMax * k) / 4, unit)));
  }
  s.append(svg("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle", class: "cap" }, "Context (token)"));

  // Stacked areas, bottom to top: weights (flat), recurrent state (flat), KV (linear).
  const layers: { part: Part; label: string; lo: (p: (typeof points)[0]) => number; hi: (p: (typeof points)[0]) => number }[] = [
    { part: "weights", label: "Trọng số (cố định)", lo: () => 0, hi: (p) => p.weights },
    ...(points.some((p) => p.recurrent > 0) ? [{ part: "recurrent" as Part, label: "Trạng thái hồi quy (phẳng)", lo: (p: (typeof points)[0]) => p.weights, hi: (p: (typeof points)[0]) => p.weights + p.recurrent }] : []),
    { part: "kv", label: "KV cache (tăng theo context)", lo: (p) => p.weights + p.recurrent, hi: (p) => p.weights + p.recurrent + p.kv },
  ];
  for (const l of layers) {
    const d = points.map((p) => `${x(p.ctx)},${y(l.hi(p))}`).concat([...points].reverse().map((p) => `${x(p.ctx)},${y(l.lo(p))}`)).join(" ");
    const poly = svg("polygon", { points: d, fill: `var(--c-${l.part})`, tabindex: 0, role: "button", "data-part": l.part,
      "aria-label": l.label, class: "seg", stroke: "none" });
    poly.append(svg("title", {}, l.label));
    poly.addEventListener("click", () => show(l.part));
    poly.addEventListener("keydown", (e) => { if ((e as KeyboardEvent).key === "Enter") show(l.part); });
    s.append(poly);
  }
  // Uncertainty band of total use.
  const band = points.map((p) => `${x(p.ctx)},${y(p.used.high)}`).concat([...points].reverse().map((p) => `${x(p.ctx)},${y(p.used.low)}`)).join(" ");
  s.append(svg("polygon", { points: band, fill: "var(--c-band)", opacity: 0.15, "pointer-events": "none" }));
  // Hardware capacity line (clickable: shows how capacity is derived).
  const cap = svg("line", { x1: L, x2: W - R, y1: y(v.capacity), y2: y(v.capacity), stroke: "var(--c-capacity)", "stroke-width": 3,
    "stroke-dasharray": "8 4", class: "seg", tabindex: 0, role: "button", "data-part": "free", "aria-label": `Dung lượng ${fmt(v.capacity, unit)}` });
  cap.addEventListener("click", () => show("free"));
  cap.addEventListener("keydown", (e) => { if ((e as KeyboardEvent).key === "Enter") show("free"); });
  s.append(cap, svg("text", { x: W - R, y: y(v.capacity) - 6, "text-anchor": "end", class: "cap" }, `Dung lượng ${fmt(v.capacity, unit)}`));
  // Crossings: optimistic / typical / pessimistic.
  for (const [k, n, dash] of [["low", max.low, "2 3"], ["typical", max.typical, ""], ["high", max.high, "2 3"]] as const) {
    if (n == null || n >= xMax) continue;
    s.append(svg("line", { x1: x(n), x2: x(n), y1: T, y2: H - B, stroke: "var(--c-fg)", "stroke-dasharray": dash, "pointer-events": "none" }),
      svg("circle", { cx: x(n), cy: y(v.capacity), r: k === "typical" ? 6 : 4, fill: "var(--c-bg)", stroke: "var(--c-fg)", "stroke-width": 2, "pointer-events": "none" }));
    if (k === "typical") s.append(svg("text", { x: x(n) + 8, y: T + 12, class: "cap" }, `${tok(n)} token`));
  }

  const legend = $("legend");
  legend.replaceChildren(...[...layers].reverse().map((l) => el("li", {},
    el("button", { className: "legend", onclick: () => show(l.part) }, el("span", { className: `sw sw-${l.part}` }), l.label))),
    el("li", {}, "Dải mờ: tổng VRAM từ cận dưới đến cận trên (sai số theo engine). Đường đứt ngang: VRAM của phần cứng. Vòng tròn: context tối đa vừa (nét chấm = cận dưới/trên)."));
  if (selected) show(selected);
}

function show(part: Part) {
  selected = part;
  syncUrl();
  const d: Detail = last!.view.details[part];
  const rows = d.inputs.map((i) => el("tr", {},
    el("td", {}, el("code", { textContent: i.name })),
    el("td", { textContent: i.value }),
    el("td", { className: i.status === "provisional" ? "unv" : "", textContent: statusText(i.status) }),
    el("td", {}, ...(i.sources ?? []).flatMap((src) => [
      el("a", { href: src.url, target: "_blank", rel: "noopener", textContent: src.title ?? src.url }),
      ` (lấy ngày ${src.retrieved_at})`, el("br")]),
      i.note ? el("small", { textContent: i.note }) : "")));
  $("details").replaceChildren(
    el("h2", { textContent: d.title }),
    el("p", {}, "Công thức: ", el("code", { textContent: d.formula })),
    ...(d.note ? [el("p", { textContent: d.note })] : []),
    ...(rows.length ? [el("table", {}, el("thead", {}, el("tr", {}, ...["Đầu vào", "Giá trị", "Trạng thái", "Nguồn"].map((h) => el("th", { textContent: h })))),
      el("tbody", {}, ...rows))] : []),
  );
  for (const r of $("bar").querySelectorAll(".seg")) r.classList.toggle("sel", r.getAttribute("data-part") === part);
}

update();
