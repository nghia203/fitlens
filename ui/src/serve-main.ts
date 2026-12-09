import { VLLM_DEFAULT_BLOCK_SIZE } from "../../engine/src/concurrency.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { UNVERIFIED, type Detail, type UiData, type Unit, renderWarning, warnTag } from "./fitbar.ts";
import { fmtSpan } from "./layers.ts";
import {
  defaultUtil, errorText, fmtCount, fmtTps, serveDetails, serveInput, summary, TITLE, userDetail, VLLM_KV, WEIGHT_DTYPES, WEIGHT_NOTE,
  type PartKey, type ServeConfig, type ServeResult,
} from "./serve.ts";
import { applyTheme, themes, type ThemeName } from "./theme.ts";

const SVG = "http://www.w3.org/2000/svg";
const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
function svg(tag: string, attrs: Record<string, string | number>, title?: string) {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (title) e.append(Object.assign(document.createElementNS(SVG, "title"), { textContent: title }));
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
const { support } = await ask<{ support: { id: string; error: string | null }[] }>({ support: data });
// Models the vLLM pool model does not cover are left out of the list and named with the reason.
const models = data.models.filter((m) => support.find((s) => s.id === m.id)?.error == null);
const excluded = support.filter((s) => s.error != null);

const q = new URLSearchParams(location.search);
const pick = (key: string, ids: string[]) => (ids.includes(q.get(key) ?? "") ? q.get(key)! : ids[0]);
const int = (key: string, min: number, dflt: number) => (q.get(key) !== null && q.get(key) !== "" && Number(q.get(key)) >= min ? Math.floor(Number(q.get(key))) : dflt);
const urlUtil = Number(q.get("util"));
const cfg: ServeConfig = {
  model: pick("model", models.map((m) => m.id)),
  hw: pick("hw", data.hardware.map((h) => h.id)),
  wdtype: pick("wdtype", WEIGHT_DTYPES.map((w) => w.id)),
  kv: pick("kv", VLLM_KV) as KvDtype,
  util: urlUtil > 0 && urlUtil <= 1 && urlUtil !== defaultUtil(data) ? urlUtil : null,
  block: int("block", 1, VLLM_DEFAULT_BLOCK_SIZE),
  users: int("users", 0, 10),
  prompt: int("prompt", 0, 4000),
  output: int("output", 0, 1000),
};
let unit: Unit = q.get("unit") === "GiB" ? "GiB" : "GB";
let theme: ThemeName = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "light";
// A PartKey or "u<index>" (a served user).
let sel: string | null = q.get("sel");
let result: ServeResult | null = null;

document.title = `FitLens — ${TITLE}`;
$("title").textContent = TITLE;
$("wnote").textContent = WEIGHT_NOTE;
($("excluded").querySelector("summary")!).textContent = `${excluded.length} model không có trong danh sách: engine chưa mô hình hoá pool KV của vLLM cho chúng`;
$("excludedlist").replaceChildren(...excluded.map((s) => el("li", {}, el("code", { textContent: s.id }), `: ${s.error}`)));
$("excluded").hidden = !excluded.length;

const tag = (status: string) => (status === "provisional" ? ` (${UNVERIFIED})` : "");
function select(id: string, opts: { id: string; label: string }[], value: string, onChange: (v: string) => void) {
  const s = $(id) as HTMLSelectElement;
  s.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  s.onchange = () => onChange(s.value);
}
select("model", models.map((m) => ({ id: m.id, label: m.id + tag(m.status) + warnTag(m) })), cfg.model, (v) => { cfg.model = v; sel = null; update(); });
select("hw", data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status) })), cfg.hw, (v) => { cfg.hw = v; update(); });
select("wdtype", WEIGHT_DTYPES.map((w) => ({ id: w.id, label: w.label })), cfg.wdtype, (v) => { cfg.wdtype = v; update(); });
select("kv", VLLM_KV.map((k) => ({ id: k, label: k })), cfg.kv, (v) => { cfg.kv = v as KvDtype; update(); });
for (const [k, min] of [["block", 1], ["users", 0], ["prompt", 0], ["output", 0]] as const) {
  const i = $(k) as HTMLInputElement;
  i.value = String(cfg[k]);
  i.onchange = () => { if (i.value !== "" && Number(i.value) >= min) { cfg[k] = Math.floor(Number(i.value)); update(); } };
}
const utilEl = $("util") as HTMLInputElement;
utilEl.onchange = () => { const v = Number(utilEl.value); cfg.util = utilEl.value === "" ? null : v > 0 && v <= 1 ? v : cfg.util; update(); };
$("unit").onclick = () => { unit = unit === "GB" ? "GiB" : "GB"; update(); };
$("theme").onclick = () => { theme = theme === "dark" ? "light" : "dark"; update(); };

function syncUrl() {
  const p = new URLSearchParams({ model: cfg.model, hw: cfg.hw, wdtype: cfg.wdtype, kv: cfg.kv, block: String(cfg.block),
    users: String(cfg.users), prompt: String(cfg.prompt), output: String(cfg.output), unit, theme });
  if (cfg.util != null) p.set("util", String(cfg.util));
  if (sel != null) p.set("sel", sel);
  history.replaceState(null, "", `?${p}`);
}

async function update() {
  renderWarning(data, cfg.model);
  applyTheme(theme, document.documentElement);
  $("unit").textContent = `Đơn vị: ${unit}`;
  $("theme").textContent = theme === "dark" ? "Giao diện sáng" : "Giao diện tối";
  const util = cfg.util ?? defaultUtil(data);
  utilEl.value = util == null ? "" : String(util);
  utilEl.title = cfg.util == null ? `mặc định của vLLM (data/runtimes/vllm.json)${tag(data.vllm?.settings.gpu_memory_utilization_default?.status ?? "")}` : "người dùng nhập";
  syncUrl();
  try {
    result = (await ask<{ serve: ServeResult }>({ serve: serveInput(data, cfg) })).serve;
    $("summary").textContent = summary(data, cfg, result);
    render();
  } catch (e) {
    result = null;
    $("summary").textContent = errorText((e as Error).message);
    $("view").hidden = true;
    $("details").replaceChildren();
  }
}

const SHADES = ["user0", "user1", "user2"] as const;
const POOL_MAX_H = 420;
let layout = { cell: 0, cols: 0, per: 1, cells: 0 };

function drawPool() {
  const r = result!.r, t = themes[theme];
  const c = $("pool") as HTMLCanvasElement;
  const w = c.clientWidth;
  const n = r.totalBlocks.high + 1; // + null block, first cell
  // Cell size so the grid fits POOL_MAX_H; past 2 px a cell stands for `per` blocks (said in the legend).
  let cell = Math.min(18, Math.max(2, Math.floor(Math.sqrt((w * POOL_MAX_H) / n))));
  const cols = Math.max(1, Math.floor(w / cell));
  const per = Math.max(1, Math.ceil(n / (cols * Math.floor(POOL_MAX_H / cell))));
  const cells = Math.ceil(n / per);
  layout = { cell, cols, per, cells };
  const h = Math.max(cell, Math.ceil(cells / cols) * cell), dpr = devicePixelRatio || 1;
  c.style.height = `${h}px`;
  c.width = Math.round(w * dpr);
  c.height = Math.round(h * dpr);
  const g = c.getContext("2d")!;
  g.scale(dpr, dpr);
  const gap = cell >= 6 ? 1 : 0;
  const used = r.allocation.length * r.blocksPerUser;
  const selUser = sel?.startsWith("u") ? Number(sel.slice(1)) : null;
  for (let k = 0; k < cells; k++) {
    const b = k * per - 1; // usable block index of the cell's first block; -1 = null block
    const x = (k % cols) * cell, y = Math.floor(k / cols) * cell, s = cell - gap;
    if (b < 0) { g.fillStyle = t.overhead; g.fillRect(x, y, s, s); continue; }
    if (b < used) {
      const u = Math.floor(b / r.blocksPerUser);
      g.fillStyle = t[SHADES[u % SHADES.length]];
      g.fillRect(x, y, s, s);
      if (u === selUser) { g.strokeStyle = t.fg; g.lineWidth = 1; g.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1); }
    } else if (b < r.totalBlocks.typical) {
      g.strokeStyle = t.freeStroke; g.lineWidth = 1;
      if (s > 2) g.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1); else { g.fillStyle = t.freeStroke; g.globalAlpha = 0.3; g.fillRect(x, y, s, s); g.globalAlpha = 1; }
    }
    // Faded band: blocks that exist only in part of the error range (low..high).
    if (b >= r.totalBlocks.low) { g.globalAlpha = 0.25; g.fillStyle = t.band; g.fillRect(x, y, s, s); g.globalAlpha = 1; }
  }
  const u = selUser ?? 0;
  c.setAttribute("aria-valuemax", String(Math.max(0, r.allocation.length - 1)));
  c.setAttribute("aria-valuenow", String(u));
  c.setAttribute("aria-valuetext", r.allocation[u] ? userDetail(cfg, result!, u).title : "Không có người nào được cấp block");
}

function memBar() {
  const r = result!.r;
  const h = data.hardware.find((x) => x.id === cfg.hw)!;
  const total = (h.fields.memory_gb.value as number) * 1e9, W = 1000, H = 28;
  const x = (b: number) => (Math.max(0, b) / total) * W;
  const wTyp = Math.min(r.weights.typical, r.requestedBytes);
  const part = (key: PartKey, x0: number, w: number, fill: string, label: string, extra: Record<string, string | number> = {}) => {
    const e = svg("rect", { x: x0, y: 5, width: Math.max(0, w), height: H - 10, fill, tabindex: 0, role: "button", "aria-label": label, ...extra }, label);
    e.addEventListener("click", () => show(key));
    e.addEventListener("keydown", (ev) => { if ((ev as KeyboardEvent).key === "Enter" || (ev as KeyboardEvent).key === " ") { ev.preventDefault(); show(key); } });
    return e;
  };
  const m = $("mem");
  m.setAttribute("aria-label", `Bộ nhớ GPU: trọng số ${fmtSpan(r.weights, unit)}, pool KV ${r.kvPool.typical > 0 ? fmtSpan(r.kvPool, unit) : "không còn chỗ"}`);
  m.replaceChildren(
    part("weights", 0, x(wTyp), "var(--c-weights)", `Trọng số ${fmtSpan(r.weights, unit)}`),
    part("pool", x(wTyp), x(r.kvPool.typical), "var(--c-kv)", `Pool KV ${fmtSpan(r.kvPool, unit)}`),
    part("reserve", x(r.requestedBytes), x(total - r.requestedBytes), "none", "Phần vLLM không dùng (1 − gpu_memory_utilization)",
      { stroke: "var(--c-freeStroke)", "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke" }),
    svg("rect", { x: x(r.weights.low), y: 2, width: x(r.weights.high) - x(r.weights.low), height: H - 4, fill: "var(--c-band)", opacity: 0.25, "pointer-events": "none" }),
  );
}

function spark() {
  const s = result!;
  const pts = s.curve;
  $("sparkbox").hidden = !pts.length;
  if (!pts.length) return;
  const W = 1000, H = 160, top = Math.max(...pts.map((p) => p.tps.high)), xMax = pts[pts.length - 1].users;
  const x = (u: number) => ((u - 1) / Math.max(1, xMax - 1)) * (W - 20) + 10;
  const y = (v: number) => H - 10 - (v / top) * (H - 30);
  const line = (k: "low" | "typical" | "high") => pts.map((p) => `${x(p.users)},${y(p.tps[k])}`);
  const one = s.one.perUserTps!, cur = s.r.perUserTps!;
  $("sparktitle").textContent = `tok/s mỗi người giảm khi đông người: 1 người ${one.typical.toFixed(1)} tok/s`
    + (cfg.users > 1 ? `, ${cfg.users} người ${cur.typical.toFixed(1)} tok/s` : "") + " (điển hình)";
  const cap = s.r.blocksPerUser ? Math.floor(s.r.totalBlocks.typical / s.r.blocksPerUser) : 0;
  const sp = $("spark");
  sp.setAttribute("aria-label", `Đường tok/s mỗi người theo số người từ 1 đến ${xMax}: từ ${fmtTps(one)} xuống ${fmtTps(cur)}. Pool đầy từ người thứ ${cap + 1}.`);
  sp.onclick = () => show("tps");
  sp.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show("tps"); } };
  sp.replaceChildren(
    svg("polygon", { points: [...line("high"), ...line("low").reverse()].join(" "), fill: "var(--c-band)", opacity: 0.25 }),
    svg("polyline", { points: line("typical").join(" "), fill: "none", stroke: "var(--c-kv)", "stroke-width": 3, "vector-effect": "non-scaling-stroke" }),
    ...(cap + 1 <= xMax ? [svg("line", { x1: x(cap + 1), x2: x(cap + 1), y1: 0, y2: H, stroke: "var(--c-no_fit)", "stroke-dasharray": "6 4", "vector-effect": "non-scaling-stroke" }, `Pool đầy từ người thứ ${cap + 1}`)] : []),
    svg("line", { x1: x(Math.max(1, cfg.users)), x2: x(Math.max(1, cfg.users)), y1: 0, y2: H, stroke: "var(--c-fg)", "vector-effect": "non-scaling-stroke" }, `Đang chọn: ${cfg.users} người`),
  );
  $("sparknote").textContent = `Trục ngang: số người, 1 → ${xMax}. Trục dọc: tok/s mỗi người, 0 → ${top.toFixed(1)}. Đường cam: điển hình; dải mờ: khoảng sai số; vạch đứng liền: số người đang chọn${cap + 1 <= xMax ? `; vạch đứt: pool đầy từ người thứ ${cap + 1}, sau đó người mới phải chờ nên tok/s mỗi người không giảm thêm` : ""}. Trần băng thông, chưa nhân hiệu suất.`;
}

function render() {
  const s = result!, r = s.r;
  $("view").hidden = false;
  if (sel?.startsWith("u") && !r.allocation[Number(sel.slice(1))]) sel = null;
  const part = (key: PartKey, text: string) => el("li", {}, el("button", { type: "button", className: "part", textContent: text, onclick: () => show(key) }));
  $("numbers").replaceChildren(
    part("blocks", `Pool: ${fmtCount(r.totalBlocks)} block × ${r.blockSize} token, mỗi block ${fmtSpan(r.bytesPerBlock, unit)}`),
    part("served", `Mỗi người cần ${r.blocksPerUser} block (${r.tokensPerUser} token). Phục vụ cùng lúc: ${fmtCount(r.usersServed)} người`),
    part("queued", `Phải chờ: ${fmtCount(r.usersQueued)} người`),
    part("tps", r.perUserTps ? `tok/s mỗi người: ${fmtTps(r.perUserTps)}; 1 người: ${fmtTps(s.one.perUserTps!)}` : `tok/s mỗi người: chưa có${s.tpsError ? ` (${errorText(s.tpsError)})` : " (phần cứng chưa có băng thông)"}`),
    part("aggregate", `tok/s tổng: ${r.aggregateTps ? fmtTps(r.aggregateTps) : "chưa có"}`),
  );
  const sw = (cls: string, text: string, key?: PartKey) => el("li", {}, ...(key
    ? [el("button", { type: "button", className: "part", onclick: () => show(key) }, el("span", { className: `sw sw-${cls}` }), text)]
    : [el("span", { className: `sw sw-${cls}` }), text]));
  $("legend").replaceChildren(
    sw("weights", "Trọng số", "weights"), sw("kv", "Pool KV", "pool"), sw("free", "Không dùng / block trống", "reserve"),
    el("li", {}, el("span", { className: "sw sw-user0" }), el("span", { className: "sw sw-user1" }), el("span", { className: "sw sw-user2" }), "Block của từng người"),
    sw("overhead", "Null block", "null"),
    sw("band", "Khoảng sai số"),
    el("li", { className: "tip" }, "Thanh trên: trọng số, pool KV và phần vLLM không dùng. Lưới: mỗi ô là một block; các sắc cam xen kẽ, người kề nhau khác độ sáng. "
      + "Null block: vLLM giữ lại, không cấp cho ai. Dải mờ: khoảng sai số (trọng số trên thanh; block có thể có hoặc không trên lưới)."),
  );
  memBar();
  drawPool();
  if (layout.per > 1) $("legend").append(el("li", {}, `Pool lớn: mỗi ô = ${layout.per} block, màu theo block đầu của ô.`));
  const queued = r.usersQueued.typical;
  $("queue").textContent = r.kvPool.typical <= 0 ? "Không còn bộ nhớ cho pool KV: không ai được phục vụ."
    : queued > 0 ? `Hàng chờ: người ${r.allocation.length + 1}–${cfg.users} (${queued} người, điển hình) chờ đến khi có người xong và trả block.`
    : "Không ai phải chờ (điển hình).";
  spark();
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
  const s = result!;
  const user = key.startsWith("u") ? Number(key.slice(1)) : null;
  const d = user != null ? (s.r.allocation[user] ? userDetail(cfg, s, user) : null) : serveDetails(data, cfg, s, unit)[key as PartKey] ?? null;
  const prev = sel;
  sel = d ? key : null;
  syncUrl();
  if (prev !== sel && (prev?.startsWith("u") || user != null)) drawPool();
  $("details").replaceChildren(...(d ? section(d) : []));
}

// Block under a pointer position: "u<k>", "null", "free" or null.
function hit(e: MouseEvent): string | null {
  const r = result?.r;
  if (!r) return null;
  const k = Math.floor(e.offsetY / layout.cell) * layout.cols + Math.floor(e.offsetX / layout.cell);
  if (Math.floor(e.offsetX / layout.cell) >= layout.cols || k >= layout.cells) return null;
  const b = k * layout.per - 1;
  return b < 0 ? "null" : b < r.allocation.length * r.blocksPerUser ? `u${Math.floor(b / r.blocksPerUser)}` : b < r.totalBlocks.typical ? "free" : "blocks";
}
const pool = $("pool") as HTMLCanvasElement;
pool.onclick = (e) => { const k = hit(e); if (k) show(k); };
pool.onmousemove = (e) => {
  const k = hit(e);
  pool.title = !k || !result ? "" : k.startsWith("u") ? userDetail(cfg, result, Number(k.slice(1))).title
    : k === "null" ? "Null block" : k === "free" ? "Block trống" : "Block chỉ có ở cận trên của khoảng sai số";
};
pool.onkeydown = (e) => {
  const n = result?.r.allocation.length ?? 0;
  if (!n) return;
  const cur = sel?.startsWith("u") ? Number(sel.slice(1)) : null;
  const next = e.key === "ArrowRight" || e.key === "ArrowDown" ? (cur == null ? 0 : cur + 1)
    : e.key === "ArrowLeft" || e.key === "ArrowUp" ? (cur ?? 0) - 1
    : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : e.key === "Enter" || e.key === " " ? cur ?? 0 : null;
  if (next == null) return;
  e.preventDefault();
  show(`u${Math.min(n - 1, Math.max(0, next))}`);
};
addEventListener("resize", () => { if (result) render(); });

update();
