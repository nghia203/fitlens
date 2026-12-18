// ⌘K "hỏi bằng câu": parses a sentence such as "qwen 35b 4090 32k" into a configuration, on the device (nothing is sent anywhere).
// Pure: takes the id/name lists, returns ranked matches. The ⌘K palette (web/src/lib/Palette.svelte) turns them into results and verdicts.

export interface AskModel { id: string }
export interface AskHw { id: string; name: string }
export interface Parsed {
  models: string[]; // best first
  hw: string[];
  quant: string | null;
  ctx: number | null;
  gpus: number | null; // identical GPUs: "2x3090", "2x 3090", "2 × RTX 3090", "3090 x2"
  rest: string[]; // words that matched nothing (used to filter view names)
}

const STOP = new Set(["trên", "tren", "với", "voi", "có", "co", "chạy", "chay", "được", "duoc", "không", "khong", "vừa", "vua", "context", "ctx", "gpu", "card",
  "và", "va", "the", "on", "with", "in", "of", "for", "run", "fit", "fits", "can", "bằng", "dùng", "cho", "token", "?", "-", "·",
  "gì", "gi", "nào", "nao", "model", "máy", "may", "tôi", "toi", "của", "cua", "what", "which", "runs", "an", "a", "my", "i", "models", "does", "do", "is"]);
// Segments of an id or name: "google/gemma-4-31B-it" → google, gemma, 4, 31b, it.
const segs = (s: string) => s.toLowerCase().replace(/\(.*?\)/g, " ").split(/[\s/_\-,()]+/).filter(Boolean);
const hasDigit = (t: string) => /\d/.test(t);
// A word matches a segment when it is the segment, or (words with letters) a prefix of it: "qwen" ⊂ "qwen3.6", "4090" = "4090".
const hit = (w: string, seg: string) => seg === w || (/[a-z]/.test(w) && w.length >= 2 && seg.startsWith(w));
// "2 × rtx 3090", "2 x 3090" → "2xrtx 3090", "2x3090": the count sticks to the next word, as in "2x3090".
const split = (text: string) => text.toLowerCase().replace(/[“”"?!,]/g, " ").replace(/(^|\s)(\d)\s*[x×]\s*(?=\S)/g, "$1$2x").split(/\s+/);
// A count word: "2x…" before a card ("8x7b" is a model size, as in Mixtral 8x7B), or "x2" / "×2" after one.
const countOf = (w: string): { n: number; rest: string } | null => {
  const g = /^(\d)x(.*)$/.exec(w);
  if (g && !/^\d+(\.\d+)?b$/.test(g[2])) return { n: Number(g[1]), rest: g[2] };
  const s = /^[x×](\d)$/.exec(w);
  return s ? { n: Number(s[1]), rest: "" } : null;
};

export function parseAsk(text: string, models: AskModel[], hardware: AskHw[], quants: string[], featured: string[] = []): Parsed {
  let words = split(text).filter((w) => w && !STOP.has(w));
  let ctx: number | null = null, quant: string | null = null, gpus: number | null = null;

  words = words.flatMap((w) => {
    const m = /^(\d+(?:\.\d+)?)([km])$/.exec(w);
    if (m && ctx == null) { ctx = Math.round(Number(m[1]) * (m[2] === "m" ? 2 ** 20 : 1024)); return []; }
    if (/^\d{4,7}$/.test(w) && Number(w) >= 2048 && Number(w) % 1024 === 0 && ctx == null && !hardware.some((h) => segs(h.name).includes(w))) { ctx = Number(w); return []; }
    const g = countOf(w);
    if (g) { gpus = g.n; return g.rest ? [g.rest] : []; }
    return [w];
  });

  // Quant: exact id, else the family prefix ("q4" → Q4_K_M before Q4_0, the order of `quants`).
  const norm = (s: string) => s.toLowerCase().replace(/[_-]/g, "");
  words = words.filter((w) => {
    if (quant || !/^(q\d|f16|bf16|fp16|f32)/.test(w)) return true;
    const n = norm(w);
    quant = quants.find((q) => norm(q) === n) ?? quants.find((q) => norm(q).startsWith(n)) ?? null;
    return quant == null;
  });

  // Hardware: needs a word with a digit (4090, h100, m4) to match; more matched words first, then the featured list, then the shorter name.
  const hwScore = (h: AskHw) => {
    const s = segs(`${h.name} ${h.id}`);
    const m = words.filter((w) => s.some((x) => hit(w, x)));
    return m.some(hasDigit) ? m.length : 0;
  };
  const rank = (a: number, b: number) => (a === -1 ? 99 : a) - (b === -1 ? 99 : b);
  const hw = hardware.map((h) => ({ h, s: hwScore(h) })).filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s || rank(featured.indexOf(a.h.id), featured.indexOf(b.h.id)) || a.h.name.length - b.h.name.length).map((x) => x.h.id);
  const hwWords = new Set(hw.length ? words.filter((w) => segs(hardware.find((h) => h.id === hw[0])!.name + " " + hw[0]).some((x) => hit(w, x))) : []);
  // Generic words also present in model names stay for the model ("max" is not a model word, "pro" can be).
  const left = words.filter((w) => !hwWords.has(w));

  const mScore = (m: AskModel) => { const s = segs(m.id); return left.filter((w) => s.some((x) => hit(w, x))).length; };
  const ms = models.map((m) => ({ id: m.id, s: mScore(m) })).filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s || a.id.length - b.id.length || b.id.localeCompare(a.id)).map((x) => x.id);
  const best = ms.length ? mScore(models.find((m) => m.id === ms[0])!) : 0;
  const used = new Set(ms.length ? left.filter((w) => segs(ms[0]).some((x) => hit(w, x))) : []);
  return { models: ms.filter((id) => mScore(models.find((m) => m.id === id)!) >= Math.max(1, best - 1)), hw, quant, ctx, gpus, rest: left.filter((w) => !used.has(w)) };
}

// A question that weighs setups against each other: its cards are columns to compare, not GPUs of one machine.
export const COMPARE = /so sánh|so sanh|compare|\bvs\b|\bor\b|\bhay\b|hoặc|hoac/i;

// "3090 + 4090", "2x3090 và 4090", "3090 + 3090": the GPUs of one machine when the question compares nothing, each card repeated
// by its count, at most max in all; null for one GPU or a comparison. All the same card is a count of it, as "2x3090".
export function gpusOf(text: string, hardware: AskHw[], featured: string[], max: number): string[] | null {
  const all = (COMPARE.test(text) ? [] : eachHw(text, hardware, featured, true)).flatMap((c) => Array<string>(c.n).fill(c.id)).slice(0, max);
  return all.length > 1 ? all : null;
}
// Different cards, which only the multi-GPU view takes.
export const isMix = (gpus: string[] | null): boolean => !!gpus && new Set(gpus).size > 1;

// "So sánh 3090 với 4090": one card per card word, in the order written. parseAsk's `hw` ranks every card that matches any word,
// so its top three can hold a near-namesake ("RTX 4090 D") and drop a card that was asked for. n: its count ("2x3090", "3090 x2"),
// so "3090 vs 2x3090" is two setups.
// keep: a card named twice is two entries ("3090 + 3090"); else once, as a comparison wants it.
export function eachHw(text: string, hardware: AskHw[], featured: string[] = [], keep = false): { id: string; n: number }[] {
  const out: { id: string; n: number }[] = [];
  const top = (q: string) => parseAsk(q, [], hardware, [], featured).hw[0];
  const named = (id: string, ws: string[]) => { const n = hardware.find((h) => h.id === id)!.name.toLowerCase().split(/[\s-]+/); return ws.every((w) => n.includes(w)); };
  const words = split(text);
  let next = 1;
  for (let k = 0; k < words.length; k++) {
    const w = words[k], g = countOf(w);
    // A memory size alone is no card ("16gb" would read as a 16 GB Tesla): it only qualifies the card before it.
    if (!hasDigit(w) || /^\d+gb$/.test(w)) continue;
    let id = top(w);
    // "4060 ti 16gb", "7900 xtx", "m4 max": the next words join while the card they pick has every one of them in its name.
    for (let q = [g?.rest || w]; id && k + 1 < words.length; k++) {
      const more = [...q, words[k + 1]], m = top(more.join(" "));
      if (!m || !named(m, more)) break;
      id = m; q = more;
    }
    if (!id) { if (g && /^[x×]/.test(w) && out.length) out[out.length - 1].n = g.n; else if (g) next = g.n; continue; }
    const n = g?.n ?? next;
    if (keep || !out.some((x) => x.id === id && x.n === n)) out.push({ id, n });
    next = 1;
  }
  return out;
}
