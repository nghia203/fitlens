// Static pages for search engines: one page per (model, GPU) pair with the same engine numbers the app shows, a catalogue page that
// links all of them, a sitemap. Pure functions (strings in, strings out); ui/src/seo-build.ts writes the files.
// Pages are plain HTML + site.css, no script: the numbers are fixed at build time (llama.cpp, one sequence, KV f16).
import { fitMemory, type FitResult, type Verdict } from "../../engine/src/fit.ts";
import { fitInput, fmt, UNVERIFIED, type Config, type HardwareRec, type ModelRec, type UiData } from "./fitbar.ts";
import { ctxLabel, DEFAULTS, FEATURED, hwMeta, modelMeta, modelName, shortHw } from "./kit.ts";

export const SITE = "https://hostyourllms.tech";
// The cards people ask about most: the app's featured cards plus popular consumer ones.
export const SEO_HW = [...FEATURED, "nvidia-rtx-5080", "nvidia-rtx-4080", "nvidia-rtx-5070-ti", "nvidia-rtx-4070", "nvidia-rtx-3060-12gb", "apple-m4-pro-20c"];
const CTXS = [4096, 8192, 32768, 131072];

export const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
export const modelSlug = (id: string) => id.toLowerCase().replace(/[^a-z0-9.]+/g, "-").replace(/^-|-$/g, "");
export const pairPath = (m: ModelRec, h: HardwareRec) => `vram/${modelSlug(m.id)}/${h.id}.html`;

const CLS: Record<Verdict, string> = { fits: "fits", tight: "tight", no_fit: "nofit" };
const WORD: Record<Verdict, string> = { fits: "Vừa", tight: "Sát", no_fit: "Không" };
const FULL: Record<Verdict, string> = { fits: "chạy vừa", tight: "hơi sát, chưa chắc chạy vừa", no_fit: "không chạy vừa" };

const maxCtx = (m: ModelRec) => (m.fields.max_context?.value as number | undefined) ?? 131072;
const gb = (x: number) => (x / 1e9).toFixed(1);

function run(d: UiData, m: ModelRec, h: HardwareRec, quant: string, ctx: number): FitResult {
  const c: Config = { model: m.id, hw: h.id, quant, kv: "f16", ctx, seq: 1 };
  return fitMemory(fitInput(d, c));
}

// Models and cards that get pages: Hugging Face trending order first (Pages build), then the rest; a record the engine cannot compute is skipped.
export function seoModels(d: UiData, n: number): ModelRec[] {
  const rank = new Map((d.trending ?? []).map((id, i) => [id, i]));
  const sorted = [...d.models].sort((a, b) => (rank.get(a.id) ?? 1e9) - (rank.get(b.id) ?? 1e9));
  const ok: ModelRec[] = [];
  const h = d.hardware.find((x) => x.id === DEFAULTS.hw) ?? d.hardware[0];
  for (const m of sorted) {
    if (ok.length >= n) break;
    try { run(d, m, h, DEFAULTS.quant, 4096); ok.push(m); } catch { /* shortcut: skipped silently; the build log prints the count */ }
  }
  return ok;
}
export const seoHardware = (d: UiData): HardwareRec[] => SEO_HW.map((id) => d.hardware.find((h) => h.id === id)).filter((h): h is HardwareRec => !!h);

function shell(title: string, desc: string, path: string, body: string): string {
  const url = `${SITE}/${path}`;
  return `<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${esc(title)}</title>
  <meta name="description" content="${esc(desc)}">
  <link rel="canonical" href="${esc(url)}">
  <meta property="og:type" content="website"><meta property="og:title" content="${esc(title)}"><meta property="og:description" content="${esc(desc)}"><meta property="og:url" content="${esc(url)}">
  <meta property="og:image" content="${SITE}/og.png"><meta name="twitter:card" content="summary_large_image">
  <link rel="icon" type="image/svg+xml" href="/favicon.svg">
  <link rel="stylesheet" href="/site.css">
</head>
<body class="lp">
  <header class="lp-nav"><div class="lp-in row">
    <a class="logo" href="/" aria-label="FitLens, về trang chủ"><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
    <nav class="lp-links" aria-label="Trang"><a href="/vram/">Danh mục VRAM</a></nav>
    <span class="grow"></span>
    <a class="btn primary" href="/fit.html">Mở công cụ</a>
  </div></header>
  <main class="seo">
${body}
  </main>
</body>
</html>
`;
}

const appLink = (page: string, c: { model: string; hw: string; quant: string; ctx: number }) =>
  `/${page}?${new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, ctx: String(c.ctx) })}`;

export function pairPage(d: UiData, m: ModelRec, h: HardwareRec, models: ModelRec[], cards: HardwareRec[]): { path: string; html: string } {
  const mn = modelName(m.id), hn = shortHw(h);
  const cap = h.fields.memory_gb.value as number;
  const ctxs = [...new Set([...CTXS, maxCtx(m)])].filter((c) => c <= maxCtx(m)).sort((a, b) => a - b);
  const rows = d.quants.map((q) => ({ q, cells: ctxs.map((c) => run(d, m, h, q.id, c)) }));

  const defCtx = Math.min(DEFAULTS.ctx, maxCtx(m));
  const def = run(d, m, h, DEFAULTS.quant, defCtx);
  // Best that fits: highest bits per weight, then the longest context.
  let best: { q: string; ctx: number } | null = null, bestBpw = -1;
  for (const { q, cells } of rows) {
    const bpw = q.entry.value as number;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i].verdict === "fits" && (bpw > bestBpw || (bpw === bestBpw && ctxs[i] > (best?.ctx ?? 0)))) { best = { q: q.id, ctx: ctxs[i] }; bestBpw = bpw; }
    }
  }
  const title = `${mn} trên ${hn}: có chạy được không? Cần bao nhiêu VRAM`;
  const answer = `${mn} ở mức nén ${DEFAULTS.quant} với context ${ctxLabel(defCtx)} cần khoảng ${gb(def.used.typical)} GB VRAM (ước lượng ${gb(def.used.low)}–${gb(def.used.high)} GB). ${hn} có ${cap} GB, nên kết luận: ${FULL[def.verdict]}.`;
  const advice = def.verdict === "fits" ? "" : best
    ? ` Cấu hình tốt nhất vẫn vừa card này trong bảng dưới: ${best.q}, context ${ctxLabel(best.ctx)}.`
    : ` Không mức nén nào trong bảng dưới vừa một card ${hn}; thử chia nhiều GPU hoặc đẩy bớt layer sang RAM.`;
  const desc = `${answer}${advice}`.slice(0, 300);

  const head = `<tr><th scope="col">Mức nén</th>${ctxs.map((c) => `<th scope="col">Context ${ctxLabel(c)}</th>`).join("")}</tr>`;
  const body = rows.map(({ q, cells }) => `<tr><th scope="row">${esc(q.id)} <span class="t-caption c-tertiary">${q.entry.value} bit</span></th>${cells.map((r) =>
    `<td class="v ${CLS[r.verdict]}" title="Ước lượng ${gb(r.used.low)}–${gb(r.used.high)} GB"><b>${fmt(r.used.typical, "GB")}</b><span>${WORD[r.verdict]}</span></td>`).join("")}</tr>`).join("\n");

  const hwLinks = cards.filter((x) => x.id !== h.id).map((x) => `<a href="/${pairPath(m, x)}">${esc(shortHw(x))}</a>`).join("");
  const modelLinks = models.filter((x) => x.id !== m.id).slice(0, 12).map((x) => `<a href="/${pairPath(x, h)}">${esc(modelName(x.id))}</a>`).join("");
  const unverified = [m.status !== "verified" && `hồ sơ model`, h.status !== "verified" && `thông số ${hn}`].filter(Boolean);

  return { path: pairPath(m, h), html: shell(title, desc, pairPath(m, h), `
    <p class="t-overline c-accent">${esc(modelMeta(m))} · ${esc(hn)} ${esc(hwMeta(h))}</p>
    <h1>${esc(title)}</h1>
    <p class="seo-answer"><span class="badge ${CLS[def.verdict]}">${WORD[def.verdict]}</span> ${esc(answer + advice)}</p>
    <div class="seo-cta">
      <a class="btn primary l" href="${esc(appLink("fit.html", { model: m.id, hw: h.id, quant: DEFAULTS.quant, ctx: defCtx }))}">Chỉnh cấu hình của bạn</a>
      <a class="btn l" href="${esc(appLink("gpugrid.html", { model: m.id, hw: h.id, quant: DEFAULTS.quant, ctx: defCtx }))}">Chia nhiều GPU</a>
    </div>
    <h2>Mức nén nào, context bao nhiêu thì vừa ${esc(hn)}?</h2>
    <div class="seo-table"><table>${head}\n${body}</table></div>
    <p class="t-small c-tertiary">Số trong bảng là VRAM cần dùng (trọng số + KV cache), tính cho llama.cpp, 1 người dùng, KV cache f16. Chưa gồm bộ đệm tính toán và activation của runtime, nên chỗ trống thực tế sẽ ít hơn một chút. "Sát" nghĩa là dung lượng nằm trong khoảng sai số của ước lượng: có thể vừa, có thể không.${unverified.length ? ` Lưu ý: ${unverified.join(" và ")} ${UNVERIFIED}.` : ""}</p>
    <h2>${esc(mn)} trên card khác</h2>
    <p class="seo-links">${hwLinks}</p>
    <h2>Model khác trên ${esc(hn)}</h2>
    <p class="seo-links">${modelLinks}</p>
    <p class="t-small"><a href="/vram/">← Xem cả danh mục</a></p>` ) };
}

export function indexPage(d: UiData, models: ModelRec[], cards: HardwareRec[]): { path: string; html: string } {
  const head = `<tr><th scope="col">Model</th>${cards.map((h) => `<th scope="col">${esc(shortHw(h))}<br><span class="t-caption c-tertiary">${h.fields.memory_gb.value} GB</span></th>`).join("")}</tr>`;
  const body = models.map((m) => {
    const ctx = Math.min(DEFAULTS.ctx, maxCtx(m));
    return `<tr><th scope="row">${esc(modelName(m.id))}</th>${cards.map((h) => {
      const r = run(d, m, h, DEFAULTS.quant, ctx);
      return `<td class="v ${CLS[r.verdict]}"><a href="/${pairPath(m, h)}">${WORD[r.verdict]}</a></td>`;
    }).join("")}</tr>`;
  }).join("\n");
  const title = "Model LLM nào chạy vừa GPU nào? Bảng tra VRAM";
  const desc = `Bảng tra nhanh ${models.length} model LLM trên ${cards.length} card đồ hoạ và chip phổ biến: model nào chạy vừa VRAM, model nào không. Số liệu có nguồn và khoảng sai số.`;
  return { path: "vram/index.html", html: shell(title, desc, "vram/", `
    <h1>${esc(title)}</h1>
    <p class="seo-answer">Mỗi ô là kết luận cho model ở mức nén ${DEFAULTS.quant}, context ${ctxLabel(DEFAULTS.ctx)} (hoặc tối đa của model nếu ngắn hơn), chạy bằng llama.cpp với một người dùng. Bấm vào ô để xem bảng đầy đủ theo mức nén và context.</p>
    <div class="seo-table"><table>${head}\n${body}</table></div>
    <p class="t-small c-tertiary">Muốn thử cấu hình khác? <a href="/fit.html">Mở công cụ</a> — chọn model, phần cứng, context rồi xem VRAM đi đâu.</p>`) };
}

export const sitemap = (paths: string[]) => `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${["", "fit.html", ...paths].map((p) => `  <url><loc>${esc(`${SITE}/${p}`)}</loc></url>`).join("\n")}
</urlset>
`;
export const robots = () => `User-agent: *\nAllow: /\nSitemap: ${SITE}/sitemap.xml\n`;
