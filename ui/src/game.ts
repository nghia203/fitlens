// "OOM!" (game.html): load models into a card until it is as full as you dare; past its memory the round scores 0. Pure rules: the
// deck, the deal of a day, the moves and the reference players. Every size is the engine's (fitMemory, typical value, llama.cpp, KV f16,
// one sequence), so a card in the game and the same setup in the fit view show the same number.
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type Config, type HardwareRec, type UiData } from "./fitbar.ts";
import { ctxLabel } from "./kit.ts";
import { t } from "./i18n.ts";

export const TITLE = () => "OOM!"; // out of memory, the same in both languages

// The five cards of a game, smallest first.
export const CARDS = ["nvidia-rtx-3060-12gb", "nvidia-rtx-4060-ti-16gb", "nvidia-rtx-4090", "nvidia-rtx-5090", "nvidia-rtx-a6000"];
// The deck is a fixed list, not "every model": a day's deal must stay the same when a data update adds models. [id, name, size]
const DECK: [string, string, string][] = [
  ["Qwen/Qwen3.5-0.8B", "Qwen 3.5", "0.8B"], ["Qwen/Qwen3.5-2B", "Qwen 3.5", "2B"], ["Qwen/Qwen3.5-4B", "Qwen 3.5", "4B"], ["Qwen/Qwen3.5-9B", "Qwen 3.5", "9B"],
  ["Qwen/Qwen3.8-27B", "Qwen 3.8", "27B"], ["Qwen/Qwen4-35B-A3B", "Qwen 4", "35B-A3B"], ["Qwen/Qwen3-Coder-Next", "Qwen 3 Coder Next", "80B-A3B"],
  ["google/gemma-4-E2B-it", "Gemma 4", "E2B"], ["google/gemma-4-E4B-it", "Gemma 4", "E4B"], ["google/gemma-4-12B-it", "Gemma 4", "12B"],
  ["google/gemma-4-26B-A4B-it", "Gemma 4", "26B-A4B"], ["google/gemma-4-31B-it", "Gemma 4", "31B"],
  ["ibm-granite/granite-4.2-3b", "Granite 4.2", "3B"], ["ibm-granite/granite-4.2-8b", "Granite 4.2", "8B"], ["ibm-granite/granite-4.2-30b", "Granite 4.2", "30B"],
  ["microsoft/Aion-1.0-Instruct-2.3B", "Aion 1.0", "2.3B"], ["microsoft/Phi-4-reasoning-vision-15B", "Phi 4 Vision", "15B"],
  ["allenai/Molmo3-4B", "Molmo 3", "4B"], ["allenai/Molmo3-8B", "Molmo 3", "8B"], ["allenai/Olmo-3.1-32B-Think", "Olmo 3.1 Think", "32B"],
  ["nvidia/Nemotron-Labs-Sigma-3B-instruct", "Nemotron Sigma", "3B"], ["nvidia/Nemotron-Labs-Sigma-8B-instruct", "Nemotron Sigma", "8B"],
  ["openbmb/MiniCPM-o-4_5", "MiniCPM-o 4.5", "8B"],
];
export const DECK_IDS = DECK.map(([id]) => id);
export const QUANTS = ["Q4_K_M", "Q8_0"];
const CTXS = [8192, 32768, 131072];
const HAND = 3;
const BIGGEST = 0.75; // no single card takes more than this share of the memory: a first load never ends the round

// kv: all that is not weights, so the KV cache, plus the fixed state of hybrid models such as Qwen 3.5 (state: true).
export interface Card { model: string; name: string; size: string; quant: string; ctx: number; weights: number; kv: number; bytes: number; state: boolean }
export interface Round { hw: HardwareRec; capacity: number; cards: Card[] } // cards: the shuffled pile, dealt from the front

// Same seed, same numbers, in every browser (mulberry32).
export function rng(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let x = Math.imul(a ^ (a >>> 15), 1 | a);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
// The day in the player's own time zone, as 20261223: everyone who plays that date gets the same deal.
export const daySeed = (d: Date) => d.getFullYear() * 1e4 + (d.getMonth() + 1) * 100 + d.getDate();

// A model or card missing from the data is left out; a context past the model's maximum is not a card.
export function deal(d: UiData, seed: number): Round[] {
  return CARDS.flatMap((id, r) => {
    const hw = d.hardware.find((h) => h.id === id);
    if (!hw) return [];
    let capacity = 0;
    const cards: Card[] = [];
    for (const [model, name, size] of DECK) {
      const max = d.models.find((m) => m.id === model)?.fields.max_context?.value as number | undefined;
      if (!max) continue;
      for (const quant of QUANTS) for (const ctx of CTXS.filter((c) => c <= max)) {
        const f = fitMemory(fitInput(d, { model, hw: id, quant, kv: "f16", ctx, seq: 1 } satisfies Config));
        const bytes = f.used.typical, weights = f.weights.typical;
        capacity = f.capacityBytes;
        if (bytes <= capacity * BIGGEST) cards.push({ model, name, size, quant, ctx, weights, kv: bytes - weights, bytes, state: (f.recurrent?.typical ?? 0) > 0 });
      }
    }
    const next = rng(seed * 31 + r * 977);
    for (let i = cards.length - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [cards[i], cards[j]] = [cards[j], cards[i]]; }
    return [{ hw, capacity, cards }];
  });
}

export type Mode = "day" | "free";
// hand and loaded hold positions in the round's pile; next is the first one not dealt yet. scores: one per finished round, 0 = overflow.
// sig: the pile the current round was dealt from (see restore).
export interface Game { mode: Mode; seed: number; round: number; hand: number[]; loaded: number[]; next: number; scores: number[]; peek: boolean; peeked: boolean; sig: string }
const opening = () => ({ hand: Array.from({ length: HAND }, (_, i) => i), loaded: [] as number[], next: HAND, peek: false });
const sigOf = (r?: Round) => (r ? `${r.capacity}:${r.cards.length}:${Math.round(r.cards.slice(0, 40).reduce((a, c, i) => a + (i + 1) * c.bytes, 0) / 1e6)}` : "");

export const newGame = (rounds: Round[], mode: Mode, seed: number): Game => ({ mode, seed, round: 0, ...opening(), scores: [], peeked: false, sig: sigOf(rounds[0]) });
export const finished = (rounds: Round[], g: Game) => g.round >= rounds.length;
export const roundOver = (g: Game) => g.scores.length > g.round;
export const used = (r: Round, g: Game) => g.loaded.reduce((a, i) => a + r.cards[i].bytes, 0);
export const percent = (r: Round, g: Game) => Math.round((used(r, g) / r.capacity) * 100);
export const total = (g: Game) => g.scores.reduce((a, b) => a + b, 0);

// Moves return a new game; one that is not allowed returns the same game.
export function load(rounds: Round[], g: Game, slot: number): Game {
  const r = rounds[g.round];
  if (!r || roundOver(g) || g.hand[slot] == null) return g;
  const hand = g.hand.slice();
  const loaded = [...g.loaded, hand[slot]];
  hand[slot] = g.next;
  const after: Game = { ...g, hand: hand.filter((i) => i < r.cards.length), loaded, next: g.next + 1, peek: false };
  return used(r, after) > r.capacity ? { ...after, scores: [...g.scores, 0] } : after;
}
export function stop(rounds: Round[], g: Game): Game {
  const r = rounds[g.round];
  return !r || roundOver(g) || !g.loaded.length ? g : { ...g, peek: false, scores: [...g.scores, percent(r, g)] };
}
export const nextRound = (rounds: Round[], g: Game): Game => (roundOver(g) ? { ...g, round: g.round + 1, ...opening(), sig: sigOf(rounds[g.round + 1]) } : g);
export const peek = (g: Game): Game => (g.peeked || roundOver(g) ? g : { ...g, peek: true, peeked: true });

// A saved daily game, or null when there is none for this day. The site can be deployed again during the day: when the numbers behind the
// current pile moved, that round is dealt again (its finished score stands) instead of showing loads that no longer add up.
export function restore(rounds: Round[], saved: string | null, seed: number): Game | null {
  let g: Game;
  try { g = JSON.parse(saved ?? "null"); } catch { return null; }
  const ints = (a: unknown): a is number[] => Array.isArray(a) && a.every((x) => Number.isInteger(x) && x >= 0);
  if (!g || g.mode !== "day" || g.seed !== seed || !ints(g.scores) || !ints(g.hand) || !ints(g.loaded) || !Number.isInteger(g.next)) return null;
  if (g.scores.length > rounds.length || g.scores.length < g.round || g.scores.length > g.round + 1) return null;
  if (g.sig === sigOf(rounds[g.round])) return g;
  const round = g.scores.length;
  return { ...g, round, ...opening(), sig: sigOf(rounds[round]) };
}

export type Grade = "over" | "snug" | "good" | "low";
export const SNUG = 95;
export const grade = (score: number): Grade => (score === 0 ? "over" : score >= SNUG ? "snug" : score >= 80 ? "good" : "low");

// Reference players for the end screen, played on the same deal. Each believes something about a card's size and never sees the real one
// of a card in hand; what is already loaded is on the meter for them as for the player. They load the card they expect to land fullest
// while that stays under the memory, and stop when none does.
type Guess = (c: Card, next: () => number) => number;
const PLAYERS: { id: "noKv" | "random" | "flatKv" | "good"; guess: Guess | null }[] = [
  { id: "random", guess: null },
  { id: "noKv", guess: (c) => c.weights },
  { id: "flatKv", guess: (c) => c.weights + 3e9 }, // the same 3 GB whatever the model and context
  { id: "good", guess: (c, next) => c.bytes * (1 + 0.12 * (2 * next() - 1)) * 1.05 }, // within 12%, and keeps a 5% margin
];
export type PlayerId = (typeof PLAYERS)[number]["id"];
export const playerName = (id: PlayerId) => ({
  random: t("Bốc bừa", "Picks at random"), noKv: t("Quên KV cache", "Forgets the KV cache"),
  flatKv: t("Luôn cộng 3 GB cho KV", "Always adds 3 GB for KV"), good: t("Ước lượng giỏi", "Estimates well"),
})[id];

function playOut(rounds: Round[], guess: Guess | null, next: () => number): number {
  let g = newGame(rounds, "free", 0);
  while (!finished(rounds, g)) {
    const r = rounds[g.round], free = r.capacity - used(r, g);
    let pick = -1;
    if (!guess) pick = g.loaded.length && next() < used(r, g) / r.capacity ? -1 : Math.floor(next() * g.hand.length); // the fuller, the likelier to stop
    else {
      let best = 0;
      g.hand.forEach((i, k) => { const x = guess(r.cards[i], next); if (x <= free && x > best) { best = x; pick = k; } });
      if (pick < 0 && !g.loaded.length) pick = 0; // a round needs one card
    }
    g = pick < 0 ? stop(rounds, g) : load(rounds, g, pick);
    if (roundOver(g)) g = nextRound(rounds, g);
  }
  return total(g);
}
export const RUNS = 200;
// Average score of each reference player over RUNS games of this deal.
export function reference(rounds: Round[], seed: number, runs = RUNS): { id: PlayerId; score: number }[] {
  return PLAYERS.map(({ id, guess }, k) => {
    const next = rng(seed + k * 7919);
    let sum = 0;
    for (let i = 0; i < runs; i++) sum += playOut(rounds, guess, next);
    return { id, score: Math.round(sum / runs) };
  });
}

// The line under the final score: which reference player it beats.
export function verdict(score: number, refs: { id: PlayerId; score: number }[]): string {
  const of = (id: PlayerId) => refs.find((p) => p.id === id)!.score;
  if (score >= of("good")) return t("Bạn đọc VRAM như đọc bảng cửu chương.", "You read VRAM like a times table.");
  if (score >= of("flatKv")) return t("Bạn đã biết chừa chỗ cho KV cache. Bước tiếp theo là nhớ model nào ăn KV nhiều.", "You leave room for the KV cache. Next: learn which models eat the most of it.");
  if (score >= of("random")) return t("Hơn bốc bừa rồi. Để ý context: ở 128K, KV cache có thể nặng hơn cả model.", "Better than picking at random. Watch the context: at 128K the KV cache can outweigh the model.");
  return t("Lần này thua cả bốc bừa. Thủ phạm thường là KV cache: context càng dài, nó càng lớn.", "Random picks beat you this time. The usual culprit is the KV cache: it grows with the context.");
}

// The setup of a loaded card in the fit view. Options the game does not use are set back, or a saved one would change the number there.
export const fitQuery = (r: Round, c: Card) =>
  new URLSearchParams({ model: c.model, hw: r.hw.id, quant: c.quant, kv: "f16", ctx: String(c.ctx), seq: "1", ub: "512", swa: "0", nku: "0" }).toString();
export const cardName = (c: Card) => `${c.name} ${c.size} · ${c.quant} · ${ctxLabel(c.ctx)}`;

// The result as text to paste in a chat: title, squares, link. No model names, so it spoils nothing.
export function shareText(rounds: Round[], g: Game, url: string): string {
  const day = String(g.seed), when = g.mode === "day" ? t(`${day.slice(6)}/${day.slice(4, 6)}`, `${day.slice(0, 4)}-${day.slice(4, 6)}-${day.slice(6)}`) : t("luyện tập", "practice");
  const sq: Record<Grade, string> = { over: "🟥", snug: "🟩", good: "🟨", low: "⬜" };
  return `${TITLE()} · ${when} · ${total(g)}/${rounds.length * 100}\n${g.scores.map((s) => sq[grade(s)]).join("")}\n${url}`;
}
