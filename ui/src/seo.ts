// Static pages for search engines: one page per (model, GPU) pair with the same engine numbers the app shows, a catalogue page that
// links all of them, a sitemap. Each page exists in Vietnamese (vram/…) and English (en/vram/…), linked by hreflang.
// Pure functions: what each page says (text, table cells, links). web/src/lib/seo/*.svelte draws them; SvelteKit prerenders them
// with no script: the numbers are fixed at build time (llama.cpp, one sequence, KV f16).
import { fitMemory, type FitResult, type Verdict } from "../../engine/src/fit.ts";
import { fitInput, fmt, UNVERIFIED, type Config, type HardwareRec, type ModelRec, type UiData } from "./fitbar.ts";
import { ctxLabel, DEFAULTS, FEATURED, hwMeta, modelMeta, modelName, shortHw } from "./kit.ts";

export const SITE = "https://hostyourllms.tech";
// The cards people ask about most: the app's featured cards plus popular consumer ones.
export const SEO_HW = [...FEATURED, "nvidia-rtx-5080", "nvidia-rtx-4080", "nvidia-rtx-5070-ti", "nvidia-rtx-4070", "nvidia-rtx-3060-12gb", "apple-m4-pro-20c"];
const CTXS = [4096, 8192, 32768, 131072];
export const LANGS = ["vi", "en"] as const;
export type Lang = (typeof LANGS)[number];

export const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!); // sitemap
export const modelSlug = (id: string) => id.toLowerCase().replace(/[^a-z0-9.]+/g, "-").replace(/^-|-$/g, "");
const prefix = (lang: Lang) => (lang === "vi" ? "" : `${lang}/`);
export const pairPath = (m: ModelRec, h: HardwareRec, lang: Lang = "vi") => `${prefix(lang)}vram/${modelSlug(m.id)}/${h.id}.html`;
export const indexPath = (lang: Lang = "vi") => `${prefix(lang)}vram/`;

// Hardware names carry a Vietnamese note in brackets ("GPU 80 nhân", "một GPU"); English pages translate it.
export const hwName = (h: HardwareRec, lang: Lang) =>
  lang === "vi" ? shortHw(h) : shortHw(h).replace(/\(GPU (\d+) nhân\)/, "($1-core GPU)").replace("(một GPU)", "(single GPU)");

export const CLS: Record<Verdict, string> = { fits: "fits", tight: "tight", no_fit: "nofit" };
export const T = {
  vi: {
    word: { fits: "Vừa", tight: "Sát", no_fit: "Không" } as Record<Verdict, string>,
    full: { fits: "chạy vừa", tight: "hơi sát, chưa chắc chạy vừa", no_fit: "không chạy vừa" } as Record<Verdict, string>,
    title: (m: string, h: string) => `${m} trên ${h}: có chạy được không? Cần bao nhiêu VRAM`,
    answer: (m: string, q: string, c: string, gb: string, lo: string, hi: string, h: string, cap: number, v: string) =>
      `${m} ở mức nén ${q} với context ${c} cần khoảng ${gb} GB VRAM (ước lượng ${lo}–${hi} GB). ${h} có ${cap} GB, nên kết luận: ${v}.`,
    best: (q: string, c: string) => ` Cấu hình tốt nhất vẫn vừa card này trong bảng dưới: ${q}, context ${c}.`,
    none: (h: string) => ` Không mức nén nào trong bảng dưới vừa một card ${h}; thử chia nhiều GPU hoặc đẩy bớt layer sang RAM.`,
    tune: "Chỉnh cấu hình của bạn", split: "Chia nhiều GPU", appNote: "",
    tableHead: (h: string) => `Mức nén nào, context bao nhiêu thì vừa ${h}?`, quant: "Mức nén", ctx: "Context", range: "Ước lượng",
    note: `Số trong bảng là VRAM cần dùng (trọng số + KV cache), tính cho llama.cpp, 1 người dùng, KV cache f16. Chưa gồm bộ đệm tính toán và activation của runtime, nên chỗ trống thực tế sẽ ít hơn một chút. "Sát" nghĩa là dung lượng nằm trong khoảng sai số của ước lượng: có thể vừa, có thể không.`,
    unverified: (parts: string[]) => ` Lưu ý: ${parts.join(" và ")} ${UNVERIFIED}.`, modelPart: "hồ sơ model", hwPart: (h: string) => `thông số ${h}`,
    otherCards: (m: string) => `${m} trên card khác`, otherModels: (h: string) => `Model khác trên ${h}`, back: "← Xem cả danh mục",
    navIndex: "Danh mục VRAM", open: "Mở công cụ", home: "FitLens, về trang chủ", other: "English",
    indexTitle: "Model LLM nào chạy vừa GPU nào? Bảng tra VRAM",
    indexDesc: (n: number, k: number) => `Bảng tra nhanh ${n} model LLM trên ${k} card đồ hoạ và chip phổ biến: model nào chạy vừa VRAM, model nào không. Số liệu có nguồn và khoảng sai số.`,
    indexLead: (q: string, c: string) => `Mỗi ô là kết luận cho model ở mức nén ${q}, context ${c} (hoặc tối đa của model nếu ngắn hơn), chạy bằng llama.cpp với một người dùng. Bấm vào ô để xem bảng đầy đủ theo mức nén và context.`,
    indexFoot: ["Muốn thử cấu hình khác? ", "Mở công cụ", " — chọn model, phần cứng, context rồi xem VRAM đi đâu."],
    model: "Model",
  },
  en: {
    word: { fits: "Fits", tight: "Tight", no_fit: "No" } as Record<Verdict, string>,
    full: { fits: "it fits", tight: "it is tight and may not fit", no_fit: "it does not fit" } as Record<Verdict, string>,
    title: (m: string, h: string) => `Can ${m} run on ${h}? VRAM needed`,
    answer: (m: string, q: string, c: string, gb: string, lo: string, hi: string, h: string, cap: number, v: string) =>
      `${m} at ${q} with a ${c} context needs about ${gb} GB of VRAM (estimate ${lo}–${hi} GB). The ${h} has ${cap} GB, so ${v}.`,
    best: (q: string, c: string) => ` The best setting in the table below that still fits this card: ${q} with a ${c} context.`,
    none: (h: string) => ` No quantization in the table below fits a single ${h}; try splitting across GPUs or offloading layers to system RAM.`,
    tune: "Try your own settings", split: "Split across GPUs", appNote: "The interactive tool is in Vietnamese for now; the numbers and model names read the same.",
    tableHead: (h: string) => `Which quantization and context fit the ${h}?`, quant: "Quantization", ctx: "Context", range: "Estimate",
    note: `Numbers are the VRAM needed (weights + KV cache) for llama.cpp, one user, f16 KV cache. Runtime compute buffers and activations are not included, so real free memory is a little lower. "Tight" means the card's memory falls inside the estimate's error range: it may or may not fit.`,
    unverified: (parts: string[]) => ` Not yet verified: ${parts.join(" and ")}.`, modelPart: "the model profile", hwPart: (h: string) => `the ${h} specs`,
    otherCards: (m: string) => `${m} on other cards`, otherModels: (h: string) => `Other models on the ${h}`, back: "← See the full table",
    navIndex: "VRAM table", open: "Open the tool", home: "FitLens home", other: "Tiếng Việt",
    indexTitle: "Which LLM fits which GPU? VRAM lookup table",
    indexDesc: (n: number, k: number) => `Quick lookup of ${n} LLMs on ${k} popular graphics cards and chips: which ones fit in VRAM and which do not. Every number has a source and an error range.`,
    indexLead: (q: string, c: string) => `Each cell is the verdict for the model at ${q} with a ${c} context (or the model's maximum if shorter), running in llama.cpp for one user. Click a cell for the full table by quantization and context.`,
    indexFoot: ["Want other settings? ", "Open the tool", " (in Vietnamese): pick a model, hardware and context and see where the VRAM goes."],
    model: "Model",
  },
};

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

// The head of a page: canonical url, the same page in every language (hreflang; x-default is English), the other language for the switch.
export interface Head { lang: Lang; title: string; desc: string; url: string; alternates: [string, string][]; other: { lang: Lang; path: string } }
function head(lang: Lang, title: string, desc: string, paths: Record<Lang, string>): Head {
  const other: Lang = lang === "vi" ? "en" : "vi";
  return { lang, title, desc, url: `${SITE}/${paths[lang]}`, other: { lang: other, path: `/${paths[other]}` },
    alternates: [...LANGS.map((l): [string, string] => [l, `${SITE}/${paths[l]}`]), ["x-default", `${SITE}/${paths.en}`]] };
}

const appLink = (page: string, c: { model: string; hw: string; quant: string; ctx: number }) =>
  `/${page}?${new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, ctx: String(c.ctx) })}`;

export interface Cell { cls: string; word: string; gb: string; range: string; href?: string }
export interface PairPage {
  path: string; head: Head; overline: string; verdict: { cls: string; word: string }; answer: string; tune: string; split: string; appNote: string;
  tableHead: string; columns: string[]; rows: { quant: string; bits: string; cells: Cell[] }[]; note: string;
  otherCards: string; cardLinks: [string, string][]; otherModels: string; modelLinks: [string, string][];
}

export function pairPage(d: UiData, m: ModelRec, h: HardwareRec, models: ModelRec[], cards: HardwareRec[], lang: Lang = "vi"): PairPage {
  const t = T[lang];
  const mn = modelName(m.id), hn = hwName(h, lang);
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
  const title = t.title(mn, hn);
  const answer = t.answer(mn, DEFAULTS.quant, ctxLabel(defCtx), gb(def.used.typical), gb(def.used.low), gb(def.used.high), hn, cap, t.full[def.verdict]);
  const advice = def.verdict === "fits" ? "" : best ? t.best(best.q, ctxLabel(best.ctx)) : t.none(hn);
  const unverified = [m.status !== "verified" && t.modelPart, h.status !== "verified" && t.hwPart(hn)].filter((x): x is string => !!x);
  const cfg = { model: m.id, hw: h.id, quant: DEFAULTS.quant, ctx: defCtx };
  const paths = Object.fromEntries(LANGS.map((l) => [l, pairPath(m, h, l)])) as Record<Lang, string>;
  return {
    path: paths[lang], head: head(lang, title, `${answer}${advice}`.slice(0, 300), paths),
    overline: `${modelMeta(m)} · ${hn} ${hwMeta(h)}`, verdict: { cls: CLS[def.verdict], word: t.word[def.verdict] }, answer: answer + advice,
    tune: appLink("fit.html", cfg), split: appLink("gpugrid.html", cfg), appNote: t.appNote, tableHead: t.tableHead(hn),
    columns: [t.quant, ...ctxs.map((c) => `${t.ctx} ${ctxLabel(c)}`)],
    rows: rows.map(({ q, cells }) => ({ quant: q.id, bits: `${q.entry.value} bit`, cells: cells.map((r) =>
      ({ cls: CLS[r.verdict], word: t.word[r.verdict], gb: fmt(r.used.typical, "GB"), range: `${t.range} ${gb(r.used.low)}–${gb(r.used.high)} GB` })) })),
    note: t.note + (unverified.length ? t.unverified(unverified) : ""),
    otherCards: t.otherCards(mn), cardLinks: cards.filter((x) => x.id !== h.id).map((x) => [`/${pairPath(m, x, lang)}`, hwName(x, lang)]),
    otherModels: t.otherModels(hn), modelLinks: models.filter((x) => x.id !== m.id).slice(0, 12).map((x) => [`/${pairPath(x, h, lang)}`, modelName(x.id)]),
  };
}

export interface IndexPage { path: string; head: Head; lead: string; columns: { name: string; gb: string }[]; rows: { model: string; cells: Cell[] }[]; foot: string[] }
export function indexPage(d: UiData, models: ModelRec[], cards: HardwareRec[], lang: Lang = "vi"): IndexPage {
  const t = T[lang];
  const paths = Object.fromEntries(LANGS.map((l) => [l, indexPath(l)])) as Record<Lang, string>;
  return {
    path: `${indexPath(lang)}index.html`, head: head(lang, t.indexTitle, t.indexDesc(models.length, cards.length), paths), lead: t.indexLead(DEFAULTS.quant, ctxLabel(DEFAULTS.ctx)),
    columns: cards.map((h) => ({ name: hwName(h, lang), gb: `${h.fields.memory_gb.value} GB` })),
    rows: models.map((m) => {
      const ctx = Math.min(DEFAULTS.ctx, maxCtx(m));
      return { model: modelName(m.id), cells: cards.map((h) => { const r = run(d, m, h, DEFAULTS.quant, ctx);
        return { cls: CLS[r.verdict], word: t.word[r.verdict], gb: "", range: "", href: `/${pairPath(m, h, lang)}` }; }) };
    }),
    foot: t.indexFoot,
  };
}

export const sitemap = (paths: string[]) => `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${["", "fit.html", ...paths].map((p) => `  <url><loc>${esc(`${SITE}/${p}`)}</loc></url>`).join("\n")}
</urlset>
`;
export const robots = () => `User-agent: *\nAllow: /\nSitemap: ${SITE}/sitemap.xml\n`;
