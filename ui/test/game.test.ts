// "Vừa khít" (game.ts): same day, same deal; the numbers on a card are the fit view's; the rules of a round; a saved day comes back.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type UiData } from "../src/fitbar.ts";
import { modelSlug } from "../src/seo.ts";
import * as G from "../src/game.ts";
import { setLang } from "../src/i18n.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const file = (id: string) => `data/models/${id.toLowerCase().replace("/", "--")}.json`;
const quant = read("data/quant/llama-cpp-gguf.json");
const data: UiData = {
  relErr: { value: 0.25, label: "test", source: "test" },
  models: G.DECK_IDS.map(file).filter((f) => existsSync(join(root, f))).map((f) => { const m = read(f); return { id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }; }),
  hardware: G.CARDS.map((id) => read(`data/hardware/${id}.json`)),
  quants: Object.entries(quant.entries).map(([id, entry]) => ({ id, measured_on: quant.measured_on, entry: entry as never })),
};
const DAY = 20261223;
const rounds = G.deal(data, DAY);
const start = () => G.newGame(rounds, "day", DAY);
// Loads slot 0 until the round ends by itself.
const overflow = (g: G.Game) => { while (!G.roundOver(g)) g = G.load(rounds, g, 0); return g; };

test("deck: every model has a profile, and the file names above are right", () => {
  assert.equal(data.models.length, G.DECK_IDS.length);
  assert.equal(new Set(G.DECK_IDS.map(modelSlug)).size, G.DECK_IDS.length);
});

test("the deal depends on the seed only", () => {
  const order = (rs: G.Round[]) => rs.map((r) => r.cards.map(G.cardName));
  assert.deepEqual(order(G.deal(data, DAY)), order(rounds));
  assert.notDeepEqual(order(G.deal(data, DAY + 1)), order(rounds));
  assert.equal(G.daySeed(new Date(2026, 11, 23, 23, 59)), DAY); // local date
  // Models added to the data (a daily update) do not change the deal.
  assert.deepEqual(order(G.deal({ ...data, models: [{ ...data.models[0], id: "new/model" }, ...data.models] }, DAY)), order(rounds));
});

test("a card shows the engine's number for the same setup, and is one the model supports", () => {
  assert.equal(rounds.length, 5);
  for (const r of rounds) {
    assert.equal(r.capacity, (r.hw.fields.memory_gb.value as number) * 1e9);
    assert.equal(new Set(r.cards.map(G.cardName)).size, r.cards.length); // a pile has each card once
    for (const c of r.cards) {
      const f = fitMemory(fitInput(data, { model: c.model, hw: r.hw.id, quant: c.quant, kv: "f16", ctx: c.ctx, seq: 1 }));
      assert.equal(c.bytes, f.used.typical);
      assert.equal(c.weights + c.kv, c.bytes);
      assert.equal(c.state, /qwen/i.test(c.model), c.model); // of the deck, only the Qwen hybrids hold a fixed state
      assert.ok(c.bytes <= 0.75 * r.capacity);
      assert.ok(c.ctx <= (data.models.find((m) => m.id === c.model)!.fields.max_context.value as number));
    }
    assert.ok(r.cards.reduce((a, c) => a + c.bytes, 0) > 3 * r.capacity, "the pile cannot run out before the card is full");
  }
});

test("a round: load, deal a new card, stop at the percentage", () => {
  let g = start();
  assert.equal(G.stop(rounds, g), g); // nothing loaded yet
  g = G.load(rounds, g, 1);
  assert.deepEqual([g.loaded, g.hand, g.next], [[1], [0, 3, 2], 4]);
  assert.equal(G.used(rounds[0], g), rounds[0].cards[1].bytes);
  g = G.stop(rounds, g);
  assert.deepEqual(g.scores, [Math.round((rounds[0].cards[1].bytes / rounds[0].capacity) * 100)]);
  assert.equal(G.load(rounds, g, 0), g); // the round is over
  assert.equal(G.stop(rounds, g), g);
  g = G.nextRound(rounds, g);
  assert.deepEqual([g.round, g.loaded, g.hand], [1, [], [0, 1, 2]]);
  assert.equal(G.nextRound(rounds, g), g); // not before the round is over
});

test("past the memory the round scores 0; five rounds end the game", () => {
  let g = start();
  for (let r = 0; r < 5; r++) {
    g = overflow(g);
    assert.equal(g.scores[r], 0);
    assert.ok(G.used(rounds[r], g) > rounds[r].capacity);
    g = G.nextRound(rounds, g);
  }
  assert.ok(G.finished(rounds, g));
  assert.equal(G.total(g), 0);
  assert.equal(G.load(rounds, g, 0), g);
});

test("one peek per game, for the hand on the table only", () => {
  let g = G.peek(start());
  assert.ok(g.peek && g.peeked);
  g = G.load(rounds, g, 0);
  assert.ok(!g.peek && g.peeked);
  assert.equal(G.peek(g), g);
});

test("restore: the same day comes back, another day or broken storage does not", () => {
  const g = G.stop(rounds, G.load(rounds, start(), 2));
  assert.deepEqual(G.restore(rounds, JSON.stringify(g), DAY), g);
  assert.equal(G.restore(rounds, JSON.stringify(g), DAY + 1), null);
  for (const bad of [null, "", "{", "null", "1", "{}", '{"mode":"day","seed":20261223}', JSON.stringify({ ...g, scores: [1, 2, 3] }), JSON.stringify({ ...g, hand: ["x"] })]) assert.equal(G.restore(rounds, bad, DAY), null, String(bad));
  let done = start();
  for (let r = 0; r < 5; r++) done = G.nextRound(rounds, G.stop(rounds, G.load(rounds, done, 0)));
  assert.deepEqual(G.restore(rounds, JSON.stringify(done), DAY), done);
});

test("restore: a pile whose numbers changed is dealt again, finished scores stand", () => {
  const moved = G.deal({ ...data, models: data.models.slice(1) }, DAY); // a deploy during the day dropped a model
  const mid = G.load(rounds, G.nextRound(rounds, G.stop(rounds, G.load(rounds, start(), 0))), 0);
  const a = G.restore(moved, JSON.stringify(mid), DAY)!;
  assert.deepEqual([a.round, a.scores, a.loaded, a.hand], [1, mid.scores, [], [0, 1, 2]]);
  const b = G.restore(moved, JSON.stringify(G.stop(rounds, mid)), DAY)!;
  assert.deepEqual([b.round, b.scores.length, b.loaded], [2, 2, []]);
  assert.equal(G.restore(moved, JSON.stringify(a), DAY)!.sig, a.sig); // settled: dealt again only once
});

test("reference players: knowing the KV cache pays off", () => {
  const sum: Record<string, number> = {};
  for (let i = 0; i < 40; i++) for (const p of G.reference(G.deal(data, 20260101 + i * 7), i, 20)) sum[p.id] = (sum[p.id] ?? 0) + p.score / 40;
  assert.ok(sum.good > sum.flatKv + 30 && sum.flatKv > sum.random + 60 && sum.flatKv > sum.noKv + 60, JSON.stringify(sum));
  assert.deepEqual(G.reference(rounds, DAY), G.reference(rounds, DAY)); // the same bars on every visit
});

test("verdict: one line per reference player beaten", () => {
  const refs = [{ id: "random", score: 250 }, { id: "noKv", score: 230 }, { id: "flatKv", score: 380 }, { id: "good", score: 450 }] as const;
  assert.equal(new Set([100, 250, 380, 450].map((s) => G.verdict(s, [...refs]))).size, 4);
  assert.equal(G.verdict(449, [...refs]), G.verdict(380, [...refs]));
});

test("share text: date, squares and link in the page's language, no model names", () => {
  const g = { ...start(), round: 5, scores: [96, 81, 0, 40, 100] };
  assert.equal(G.shareText(rounds, g, "https://x/game.html"), "Vừa khít · 23/12 · 317/500\n🟩🟨🟥⬜🟩\nhttps://x/game.html");
  setLang("en");
  assert.equal(G.shareText(rounds, { ...g, mode: "free" }, "u").split("\n")[0], "Snug Fit · practice · 317/500");
  assert.equal(G.shareText(rounds, g, "u").split("\n")[0], "Snug Fit · 2026-12-23 · 317/500");
  setLang("vi");
});

test("the link of a card opens the same setup in the fit view", () => {
  const q = new URLSearchParams(G.fitQuery(rounds[2], rounds[2].cards[0]));
  assert.equal(q.get("hw"), "nvidia-rtx-4090");
  assert.deepEqual([q.get("kv"), q.get("seq"), q.get("swa"), q.get("nku"), q.get("ub")], ["f16", "1", "0", "0", "512"]);
});
