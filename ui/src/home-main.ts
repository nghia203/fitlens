// Home page: the real fit tool in miniature (same engine and data as the "Có vừa không?" view), the eight views with a picture each, and
// popular hardware to try. The choice made here is carried into whichever view opens next.
import { fitMemory } from "../../engine/src/fit.ts";
import { buildView, clampContext, fitInput, fmt, type Config, type UiData, type View } from "./fitbar.ts";
import { PAGES, carry } from "./nav.ts";
import { fillSelect, familyOf, vendorGroup } from "./picker.ts";
import { applyTheme } from "./theme.ts";

const ABOUT: Record<string, string> = {
  "fit.html": "VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và có vừa không.",
  "curve.html": "Context dài nhất chạy được trước khi hết bộ nhớ.",
  "layers.html": "Từng layer giữ bao nhiêu KV cache hoặc trạng thái.",
  "gpugrid.html": "Chia model qua nhiều GPU hoặc offload sang RAM.",
  "matrix.html": "So các mức quant trên cùng một phần cứng.",
  "serve.html": "Số người dùng phục vụ đồng thời với vLLM.",
  "roofline.html": "Tốc độ decode ước lượng và nút thắt.",
  "compare.html": "Đặt nhiều cấu hình cạnh nhau.",
};
// One small picture per view, drawn with the same part colours as the charts.
const bars = (rows: [number, number, string][]) => rows.map(([x, w, c]) => `<rect class="${c}" x="${x}" y="22" width="${w}" height="22" rx="2"/>`).join("");
const THUMB: Record<string, string> = {
  "fit.html": `<g class="g">${bars([[4, 84, "w"], [88, 30, "k"]])}<rect x="118" y="22" width="38" height="22" rx="2" fill="none" stroke="var(--c-muted)" stroke-dasharray="3 3"/></g><line x1="156" y1="12" x2="156" y2="54" stroke="var(--c-fg)" stroke-width="2"/>`,
  "curve.html": `<line class="cp" x1="4" x2="156" y1="22" y2="22"/><polyline class="ln" points="4,54 40,49 80,40 120,27 156,6"/><circle cx="126" cy="22" r="3.5" fill="var(--c-fg)"/>`,
  "layers.html": `<g class="g">${Array.from({ length: 9 }, (_, i) => `<rect class="${i % 4 === 3 ? "k" : "w"}" x="4" y="${4 + i * 6.4}" width="${i % 4 === 3 ? 152 : 40}" height="4.2" rx="2"/>`).join("")}</g>`,
  "gpugrid.html": `<g class="g">${[0, 1, 2].map((i) => `<rect class="ol" x="${6 + i * 52}" y="6" width="46" height="52" rx="3"/><rect class="w" x="${9 + i * 52}" y="${58 - 4 - 30 + (i === 2 ? 14 : 0)}" width="40" height="${30 - (i === 2 ? 14 : 0)}" rx="2"/><rect class="k" x="${9 + i * 52}" y="${58 - 4 - 30 + (i === 2 ? 14 : 0) - 10}" width="40" height="10" rx="2"/>`).join("")}</g>`,
  "matrix.html": Array.from({ length: 15 }, (_, i) => { const c = i % 5, r = (i / 5) | 0; return `<rect x="${4 + c * 31}" y="${4 + r * 20}" width="27" height="16" rx="3" fill="var(--c-weights)" opacity="${(0.18 + 0.16 * ((c + (2 - r)) % 5)).toFixed(2)}"/>`; }).join("") + `<rect x="66" y="24" width="27" height="16" rx="3" fill="none" stroke="var(--c-fg)" stroke-width="2"/>`,
  "serve.html": `<g class="g">${[0, 1, 2, 3, 4, 5].map((i) => `<rect class="w" x="${8 + i * 25}" y="40" width="19" height="16" rx="2"/><rect class="k" x="${8 + i * 25}" y="${40 - (6 + (i % 3) * 7)}" width="19" height="${6 + (i % 3) * 7 - 2}" rx="2"/>`).join("")}</g>`,
  "roofline.html": `<polyline class="ln" points="4,58 60,14 156,14"/><circle cx="60" cy="14" r="3.5" fill="var(--c-fg)"/><line class="ol" x1="60" x2="60" y1="14" y2="58"/><circle cx="104" cy="14" r="3" fill="var(--c-weights)"/><circle cx="34" cy="36" r="3" fill="var(--c-recurrent)"/>`,
  "compare.html": `<g class="g">${bars([[8, 56, "w"], [64, 18, "k"], [92, 36, "w"], [128, 28, "k"]])}</g><line x1="86" x2="86" y1="12" y2="54" stroke="var(--c-rule)" stroke-width="2"/>`,
};
const FEATURED = ["nvidia-h100-sxm", "nvidia-rtx-5090", "nvidia-rtx-4090", "nvidia-rtx-3090", "amd-rx-7900-xtx", "apple-m3-ultra-80c", "apple-m4-max", "nvidia-a100-sxm4-40gb"];
const CTX = [[4096, "4K"], [8192, "8K"], [32768, "32K"], [131072, "128K"]] as const;

const $ = (id: string) => document.getElementById(id)!;
function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<Omit<HTMLElementTagNameMap[K], "style">> & { style?: string } = {}, ...kids: (Node | string)[]) {
  const { style, ...rest } = props;
  const e = Object.assign(document.createElement(tag), rest);
  if (style) e.setAttribute("style", style);
  e.append(...kids);
  return e;
}
const data: UiData = await (await fetch(new URL("./data.json", import.meta.url))).json();

// site.js has already put the stored query back into the URL if this tab has one; replaceState below stores it again and clears the bar.
const q = new URLSearchParams(location.search || sessionStorage.getItem("fitlens:q") || "");
const has = <T extends { id: string }>(xs: T[], id: string | null, fallback: string) => (xs.some((x) => x.id === id) ? id! : xs.some((x) => x.id === fallback) ? fallback : xs[0].id);
const cfg: Config = {
  model: has(data.models, q.get("model"), "google/gemma-4-31B-it"),
  hw: has(data.hardware, q.get("hw"), "nvidia-rtx-4090"),
  quant: has(data.quants, q.get("quant"), "Q4_K_M"),
  kv: "f16", ctx: CTX.some(([n]) => n === Number(q.get("ctx"))) ? Number(q.get("ctx")) : 8192, seq: 1, ub: 512,
};
const dark = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches);
applyTheme(dark ? "dark" : "light", document.documentElement);

// Persistent bar elements so a change slides instead of redrawing.
const PARTS = ["weights", "kv", "recurrent", "free"] as const;
const seg = Object.fromEntries(PARTS.map((p) => [p, el("div", { className: `seg seg-${p}` })])) as unknown as Record<(typeof PARTS)[number], HTMLElement>;
for (const p of PARTS) if (p !== "free") { seg[p].style.background = `var(--c-${p})`; seg[p].style.color = `var(--c-on${p[0].toUpperCase()}${p.slice(1)})`; }
const cap = el("div", { className: "cap" });
$("bar").append(...PARTS.map((p) => seg[p]), cap);
const ICON = { fits: "✓", tight: "≈", no_fit: "✕" } as const;

function draw() {
  clampContext(data, cfg);
  let v: View | null = null;
  let err = "";
  try { v = buildView(data, cfg, fitMemory(fitInput(data, cfg)), "GB"); } catch (e) { err = (e as Error).message; }
  const verdict = $("verdict");
  if (!v) {
    verdict.removeAttribute("data-v");
    verdict.textContent = err || "Chưa tính được cấu hình này";
    $("legend").replaceChildren(); $("capnote").textContent = "";
    for (const p of PARTS) seg[p].style.width = "0";
    return;
  }
  verdict.dataset.v = v.verdict;
  verdict.replaceChildren(`${ICON[v.verdict]} ${v.verdictText}`, ...(v.unverified ? [el("small", { textContent: "dùng dữ liệu chưa xác minh" })] : []));
  const pc = (x: number) => `${(x / v!.scaleMax) * 100}%`;
  for (const p of PARTS) {
    const s = v.segments.find((x) => x.part === p);
    seg[p].style.left = s ? pc(s.from) : "0";
    seg[p].style.width = s ? pc(s.to - s.from) : "0";
    seg[p].textContent = s && (s.to - s.from) / v.scaleMax > 0.16 && p !== "free" ? s.label : "";
    seg[p].style.padding = s ? "0 .6rem" : "0"; // a hidden part must not keep its padding as a visible sliver seg[p].style.display = "flex"; seg[p].style.alignItems = "center"; seg[p].style.fontSize = ".78rem"; seg[p].style.fontWeight = "600"; seg[p].style.whiteSpace = "nowrap"; seg[p].style.overflow = "hidden";
  }
  cap.style.left = `calc(${pc(v.capacity)} - 1px)`;
  $("capnote").textContent = `Dung lượng ${fmt(v.capacity, "GB")} · cần ${fmt(v.band.low, "GB")} – ${fmt(v.band.high, "GB")}`;
  $("legend").replaceChildren(...v.segments.map((s) => el("li", {}, el("i", { className: "sw", style: s.part === "free" ? "border:1px dashed var(--c-freeStroke)" : `background:var(--c-${s.part})` }), el("b", { textContent: s.label }), el("span", { className: "t", textContent: s.text }))));
}

const cardLinks = PAGES.filter(([href]) => href !== "index.html").map(([href, title]) => {
  const a = el("a", {}, el("span", { className: "pic", innerHTML: `<svg viewBox="0 0 160 64" aria-hidden="true">${THUMB[href] ?? ""}</svg>` }), el("b", { textContent: title }), el("span", { className: "d", textContent: ABOUT[href] ?? "" }));
  return [href, a] as const;
});
$("cards").append(...cardLinks.map(([, a]) => el("li", {}, a)));
const cta = [["cta1", "fit.html"], ["cta2", "compare.html"], ["cta3", "fit.html"]] as const;

function sync() {
  q.set("model", cfg.model); q.set("hw", cfg.hw); q.set("ctx", String(cfg.ctx)); q.set("quant", cfg.quant);
  history.replaceState(null, "", `?${q}`);
  const href = (h: string) => { const s = carry(q, h).toString(); return h + (s ? `?${s}` : ""); };
  for (const [h, a] of cardLinks) a.href = href(h);
  for (const [id, h] of cta) ($(id) as HTMLAnchorElement).href = href(h);
  document.querySelectorAll<HTMLButtonElement>("#hwtiles button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.hw === cfg.hw)));
  document.querySelectorAll<HTMLButtonElement>("#ctx button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.ctx) === cfg.ctx)));
  draw();
}

const tag = (status: string) => (status === "provisional" ? " (chưa xác minh)" : "");
const refillHw = () => fillSelect($("hw") as HTMLSelectElement, data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status), group: vendorGroup(h.vendor) })), cfg.hw, (v) => { cfg.hw = v; sync(); });
fillSelect($("model") as HTMLSelectElement, data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status), group: familyOf(m.id) })), cfg.model, (v) => { cfg.model = v; sync(); });
refillHw();
$("ctx").append(...CTX.map(([n, label]) => el("button", { type: "button", textContent: label, onclick: () => { cfg.ctx = n; sync(); } }, )));
$("ctx").querySelectorAll("button").forEach((b, i) => ((b as HTMLButtonElement).dataset.ctx = String(CTX[i][0])));

const gb = (h: UiData["hardware"][number]) => Number(h.fields.memory_gb?.value);
const tiles = FEATURED.map((id) => data.hardware.find((h) => h.id === id)).filter((h): h is UiData["hardware"][number] => !!h && gb(h) > 0);
const top = Math.max(...tiles.map(gb));
$("hwtiles").append(...tiles.map((h) => {
  const bw = h.fields.memory_bandwidth_gbs?.value;
  const b = el("button", { type: "button", onclick: () => { cfg.hw = h.id; sync(); refillHw(); } },
    el("span", { className: "n", textContent: h.name }),
    el("span", { className: "gb" }, `${gb(h)} `, el("small", { textContent: "GB bộ nhớ" })),
    el("span", { className: "m" }, el("i", { style: `width:${Math.max(3, (gb(h) / top) * 100)}%` })),
    el("span", { className: "bw", textContent: bw ? `${bw} GB/s băng thông` : "" }));
  b.dataset.hw = h.id;
  return el("li", {}, b);
}));

const e = data.relErr.value;
const pct = (x: number) => `±${(x * 100).toLocaleString("vi-VN", { maximumFractionDigits: 1 })}%`;
const stat = (n: string, label: string) => el("li", {}, el("b", { textContent: n }), el("span", { textContent: label }));
$("stats").append(
  stat(String(data.models.length), "model có hồ sơ, mỗi trường kèm nguồn"),
  stat(String(data.hardware.length), "phần cứng: GPU rời, Apple Silicon, card trung tâm dữ liệu"),
  stat(typeof e === "number" ? pct(e) : pct(e.weights), "sai số trọng số, phân vị 90 so với file thật"),
  stat(data.speedRelErr ? pct(data.speedRelErr.value) : "—", "sai số tốc độ decode, phân vị 90 trên ca đo"),
);
sync();
