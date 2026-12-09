import { parseUb, clampContext, UNVERIFIED, renderWarning, warnTag, type Detail, type UiData, type Unit } from "./fitbar.ts";
import {
  caveats, fmtMsRange, fmtTps, PART_LABEL, rooflineDetails, rooflineInput, summary, TITLE,
  type DetailKey, type Roofline, type RooflineConfig, type TimePart,
} from "./roofline.ts";
import { applyTheme, type ThemeName } from "./theme.ts";
import type { Range } from "../../engine/src/memory.ts";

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
function clickable(e: Element, key: DetailKey, label: string) {
  e.setAttribute("tabindex", "0");
  e.setAttribute("role", "button");
  e.setAttribute("data-part", key);
  e.setAttribute("aria-label", label);
  e.classList.add("seg");
  e.append(svg("title", {}, label));
  e.addEventListener("click", () => show(key));
  e.addEventListener("keydown", (ev) => { if ((ev as KeyboardEvent).key === "Enter") show(key); });
  return e;
}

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
const pick = (key: string, ids: string[]) => (ids.includes(q.get(key) ?? "") ? q.get(key)! : ids[0]);
const cfg: RooflineConfig = {
  model: pick("model", data.models.map((m) => m.id)),
  hw: pick("hw", data.hardware.map((h) => h.id)),
  quant: pick("quant", data.quants.map((x) => x.id)),
  ctx: Number(q.get("ctx")) > 0 ? Math.floor(Number(q.get("ctx"))) : 4096,
  ub: parseUb(q),
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
let selected = (q.get("part") as DetailKey) || null;
let details: Record<DetailKey, Detail> | null = null;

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
const ctxIn = $("ctx") as HTMLInputElement;
const ubIn = $("ub") as HTMLInputElement;
ubIn.value = String(cfg.ub);
ubIn.onchange = () => { if (Number(ubIn.value) >= 1) { cfg.ub = Math.floor(Number(ubIn.value)); update(); } };
ctxIn.onchange = () => { if (Number(ctxIn.value) >= 1) { cfg.ctx = Math.floor(Number(ctxIn.value)); update(); } };
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ ...cfg, ctx: String(cfg.ctx), ub: String(cfg.ub), unit, theme });
  if (selected) p.set("part", selected);
  history.replaceState(null, "", `?${p}`);
}

async function update() {
  renderWarning(data, cfg.model);
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  const note = clampContext(data, cfg);
  ctxIn.value = String(cfg.ctx);
  syncUrl();
  try {
    const { roofline: r } = await ask<{ roofline: Roofline }>({ roofline: rooflineInput(data, cfg) });
    details = rooflineDetails(data, cfg, r, unit);
    $("summary").textContent = summary(data, cfg, r) + note;
    render(r);
  } catch (e) {
    $("summary").textContent = `Không tính được: ${(e as Error).message}`;
    for (const id of ["chart", "split", "legend", "splitlegend", "caveats"]) $(id).replaceChildren();
    details = null;
  }
}

function render(r: Roofline) {
  const { points, xMax } = r;
  const W = 800, H = 360, L = 84, R = 16, T = 16, B = 40;
  const yMax = points[0].upper.high * 1.05;
  const x = (c: number) => L + (c / xMax) * (W - L - R);
  const y = (v: number) => H - B - (v / yMax) * (H - T - B);
  const s = $("chart");
  s.setAttribute("viewBox", `0 0 ${W} ${H}`);
  s.replaceChildren(
    svg("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: "var(--c-rule)" }),
    svg("line", { x1: L, x2: L, y1: T, y2: H - B, stroke: "var(--c-rule)" }));
  for (let k = 0; k <= 4; k++) {
    s.append(svg("text", { x: x((xMax * k) / 4), y: H - B + 16, "text-anchor": "middle" }, tok(Math.round((xMax * k) / 4))),
      svg("text", { x: L - 6, y: y((yMax * k) / 4) + 4, "text-anchor": "end" }, ((yMax * k) / 4).toFixed(0)));
  }
  s.append(svg("text", { x: (L + W - R) / 2, y: H - 6, "text-anchor": "middle" }, "Context (token)"),
    svg("text", { x: 12, y: (T + H - B) / 2, transform: `rotate(-90 12 ${(T + H - B) / 2})`, "text-anchor": "middle" }, "token/s"));

  const band = (get: (p: (typeof points)[0]) => Range) => points.map((p) => `${x(p.ctx)},${y(get(p).high)}`)
    .concat([...points].reverse().map((p) => `${x(p.ctx)},${y(get(p).low)}`)).join(" ");
  const line = (get: (p: (typeof points)[0]) => number) => points.map((p) => `${x(p.ctx)},${y(get(p))}`).join(" ");
  s.append(svg("polygon", { points: band((p) => p.upper), fill: "var(--c-band)", opacity: 0.1, "pointer-events": "none" }));
  s.append(clickable(svg("polyline", { points: line((p) => p.upper.typical), fill: "none", stroke: "var(--c-capacity)", "stroke-width": 3, "stroke-dasharray": "8 4" }),
    "upper", `Trần băng thông: ${fmtTps(r.upper.typical)} tại ${cfg.ctx} token`));
  if (r.predicted) {
    s.append(svg("polygon", { points: band((p) => p.predicted!), fill: "var(--c-band)", opacity: 0.2, "pointer-events": "none" }));
    s.append(clickable(svg("polyline", { points: line((p) => p.predicted!.typical), fill: "none", stroke: "var(--c-fg)", "stroke-width": 3 }),
      "predicted", `Dự đoán: ${fmtTps(r.predicted.typical)} tại ${cfg.ctx} token`));
  }
  // Selected context.
  const cx = x(Math.min(cfg.ctx, xMax));
  s.append(svg("line", { x1: cx, x2: cx, y1: T, y2: H - B, stroke: "var(--c-muted)", "stroke-dasharray": "2 3", "pointer-events": "none" }),
    svg("text", { x: cx + 6, y: T + 12 }, `${tok(cfg.ctx)} token`));
  for (const v of [r.upper.typical, r.predicted?.typical]) {
    if (v != null) s.append(svg("circle", { cx, cy: y(v), r: 5, fill: "var(--c-bg)", stroke: "var(--c-fg)", "stroke-width": 2, "pointer-events": "none" }));
  }
  const legendItem = (key: DetailKey, sw: string, text: string) =>
    el("li", {}, el("button", { className: "legend", onclick: () => show(key) }, el("span", { className: `sw sw-${sw}` }), text));
  $("legend").replaceChildren(
    legendItem("upper", "upper", "Trần băng thông (lý thuyết)"),
    ...(r.predicted ? [legendItem("predicted", "predicted", "Dự đoán (fit từ số đo)")] : []),
    el("li", {}, el("span", { className: "sw sw-band" }), "Khoảng sai số"),
    el("li", { className: "tip" }, "Trần băng thông: đọc hết trọng số + KV mỗi token ở đúng băng thông của phần cứng. Dải mờ: khoảng low–high. Vòng tròn: giá trị tại context đang xét."));

  // Time per token, split by what it is spent on.
  const parts: TimePart[] = ["weights", "kv", "overhead"];
  const total = parts.reduce((a, p) => a + r.split[p].typical, 0);
  const SW = 800, SH = 44;
  const sp = $("split");
  sp.setAttribute("viewBox", `0 0 ${SW} ${SH}`);
  sp.replaceChildren();
  let at = 0;
  for (const p of parts) {
    const w = (r.split[p].typical / total) * SW;
    if (w <= 0) continue;
    sp.append(clickable(svg("rect", { x: at, y: 0, width: w, height: SH, fill: `var(--c-${p})` }), p, `${PART_LABEL[p]}: ${fmtMsRange(r.split[p])}`));
    const pct = Math.round((r.split[p].typical / total) * 100);
    if (w > 60) sp.append(svg("text", { x: at + 6, y: SH / 2 + 5, class: `lbl-${p}`, "pointer-events": "none" }, `${pct}%${p === r.bottleneck ? " — nghẽn" : ""}`));
    at += w;
  }
  $("splitlegend").replaceChildren(...parts.map((p) => el("li", {},
    el("button", { className: "legend", onclick: () => show(p) }, el("span", { className: `sw sw-${p}` }),
      `${PART_LABEL[p]}: ${fmtMsRange(r.split[p])} (${Math.round((r.split[p].typical / total) * 100)}%)${p === r.bottleneck ? " — chỗ nghẽn" : ""}`))),
    el("li", { className: "tip" }, r.predicted || r.split.overhead.typical > 0 ? `Tổng ≈ ${(total * 1000).toFixed(2)} ms/token (điển hình).`
      : "Chưa có fit: đây là thời gian đọc tối thiểu, chưa có overhead; tốc độ thực chậm hơn."));
  $("caveats").replaceChildren(...caveats(data, cfg).map((c) => el("li", { textContent: c })));
  if (selected && details?.[selected]) show(selected);
}

function show(key: DetailKey) {
  selected = key;
  syncUrl();
  const d = details![key];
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
  for (const e of document.querySelectorAll(".seg")) e.classList.toggle("sel", e.getAttribute("data-part") === key);
}

update();
