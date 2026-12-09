import type { FitResult } from "../../engine/src/fit.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { parseUb, clampContext, buildView, fitInput, fmt, TITLE, UNVERIFIED, type Config, type Detail, type UiData, type Unit, type View, renderWarning, warnTag } from "./fitbar.ts";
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

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let reqId = 0;
function ask<T>(input?: unknown): Promise<T> {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    const on = (e: MessageEvent) => {
      if (e.data.id !== id) return;
      worker.removeEventListener("message", on);
      e.data.error ? reject(new Error(e.data.error)) : resolve(e.data);
    };
    worker.addEventListener("message", on);
    worker.postMessage({ id, input });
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
  ub: parseUb(q),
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
for (const k of ["ctx", "seq", "ub"] as const) {
  const i = $(k) as HTMLInputElement;
  i.value = String(cfg[k]);
  i.onchange = () => { if (Number(i.value) >= 1) { cfg[k] = Math.floor(Number(i.value)); update(); } };
}
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ ...cfg, ctx: String(cfg.ctx), seq: String(cfg.seq), ub: String(cfg.ub), unit, theme });
  if (selected) p.set("part", selected);
  history.replaceState(null, "", `?${p}`);
}

async function update() {
  renderWarning(data, cfg.model);
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  const m = data.models.find((x) => x.id === cfg.model)!;
  ($("ctx") as HTMLInputElement).max = String(m.fields.max_context?.value ?? "");
  ctxNote = clampContext(data, cfg);
  ($("ctx") as HTMLInputElement).value = String(cfg.ctx);
  syncUrl();
  try {
    const { result } = await ask<{ result: FitResult }>(fitInput(data, cfg));
    last = { view: buildView(data, cfg, result, unit) };
    render(last.view);
  } catch (e) {
    $("verdict").textContent = `Không tính được: ${(e as Error).message}`;
    $("verdict").dataset.verdict = "";
    $("bar").replaceChildren();
  }
}

function render(v: View) {
  $("verdict").textContent = v.verdictText + (v.unverified ? ` — dùng dữ liệu ${UNVERIFIED}` : "") + ctxNote;
  $("verdict").dataset.verdict = v.verdict;
  const W = 800, H = 70, top = 22, x = (b: number) => (b / v.scaleMax) * W;
  const s = $("bar");
  s.setAttribute("viewBox", `0 0 ${W} ${H + 30}`);
  s.replaceChildren();
  for (const seg of v.segments) {
    const r = svg("rect", { x: x(seg.from), y: top, width: Math.max(0, x(seg.to) - x(seg.from)), height: H - top,
      fill: `var(--c-${seg.part})`, stroke: seg.part === "free" ? "var(--c-freeStroke)" : "none",
      "stroke-dasharray": seg.part === "free" ? "4 3" : "", tabindex: 0, role: "button", "data-part": seg.part,
      "aria-label": `${seg.label}: ${seg.text}`, class: seg.part === selected ? "seg sel" : "seg" });
    r.append(svg("title", {}, `${seg.label}: ${seg.text}`));
    r.addEventListener("click", () => show(seg.part));
    r.addEventListener("keydown", (e) => { if ((e as KeyboardEvent).key === "Enter") show(seg.part); });
    s.append(r);
    if (x(seg.to) - x(seg.from) > 70) {
      s.append(svg("text", { x: x(seg.from) + 6, y: top + 28, class: `lbl lbl-${seg.part}`, "pointer-events": "none" }, seg.label));
    }
  }
  // Uncertainty of total use: faded band from low to high.
  s.append(svg("rect", { x: x(v.band.low), y: top - 6, width: x(v.band.high) - x(v.band.low), height: H - top + 12,
    fill: "var(--c-band)", opacity: 0.15, "pointer-events": "none" }));
  s.append(svg("line", { x1: x(v.capacity), x2: x(v.capacity), y1: 4, y2: H + 6, stroke: "var(--c-capacity)", "stroke-width": 2 }));
  const anchor = x(v.capacity) > W - 150 ? "end" : "start";
  s.append(svg("text", { x: x(v.capacity) + (anchor === "end" ? -4 : 4), y: 14, "text-anchor": anchor, class: "cap" },
    `Dung lượng ${fmt(v.capacity, unit)}`));
  s.append(svg("text", { x: 0, y: H + 24, class: "cap" }, `Tổng dùng: ${fmt(v.band.low, unit)} – ${fmt(v.band.high, unit)} (dải mờ)`));

  const legend = $("legend");
  const items: { part: Part; label: string; text: string }[] = [...v.segments];
  const used = items.filter((it) => it.part !== "free").length;
  items.splice(used, 0, { part: "overhead", label: "Overhead / activation", text: "chưa mô hình hoá" });
  legend.replaceChildren(...items.map((it) => el("li", {},
    el("button", { className: "legend", onclick: () => show(it.part) },
      el("span", { className: `sw sw-${it.part}` }), `${it.label}: ${it.text}`))));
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
