import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { eachHw, gpusOf, isMix, parseAsk } from "../src/ask.ts";

const models = ["google/gemma-4-31B-it", "google/gemma-4-12B-it", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-35B-A3B", "nvidia/Qwen3.6-35B-A3B-NVFP4", "Qwen/Qwen3.6-27B",
  "deepseek-ai/DeepSeek-V4-Flash"].map((id) => ({ id }));
const hardware = [["nvidia-rtx-4090", "NVIDIA GeForce RTX 4090"], ["nvidia-rtx-4090-d", "NVIDIA GeForce RTX 4090 D"], ["nvidia-rtx-3090", "NVIDIA GeForce RTX 3090"],
  ["nvidia-rtx-3090-ti", "NVIDIA GeForce RTX 3090 Ti"], ["nvidia-h100-sxm", "NVIDIA H100 SXM"], ["apple-m4-max", "Apple M4 Max (cấu hình cao nhất)"],
  ["apple-m4-max-32c", "Apple M4 Max (GPU 32 nhân)"]].map(([id, name]) => ({ id, name }));
const quants = ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16", "Q4_0"];
const ask = (s: string) => parseAsk(s, models, hardware, quants, ["apple-m4-max"]);

test("model, hardware and context from a short sentence", () => {
  const p = ask("qwen 35b 4090 32k");
  assert.equal(p.models[0], "Qwen/Qwen3.6-35B-A3B");
  assert.ok(p.models.includes("Qwen/Qwen3.5-35B-A3B"));
  assert.equal(p.hw[0], "nvidia-rtx-4090");
  assert.equal(p.ctx, 32768);
});

test("Vietnamese question with filler words", () => {
  const p = ask("Gemma 4 31B trên RTX 4090, context 32K?");
  assert.equal(p.models[0], "google/gemma-4-31B-it");
  assert.equal(p.hw[0], "nvidia-rtx-4090");
  assert.equal(p.ctx, 32768);
});

test("quant family prefix and exact id", () => {
  assert.equal(ask("q4").quant, "Q4_K_M");
  assert.equal(ask("q4_0").quant, "Q4_0");
  assert.equal(ask("f16").quant, "F16");
});

test("multi-GPU and Apple names", () => {
  const p = ask("2x3090");
  assert.equal(p.gpus, 2);
  assert.equal(p.hw[0], "nvidia-rtx-3090");
  assert.equal(ask("m4 max").hw[0], "apple-m4-max");
  assert.equal(ask("h100").hw[0], "nvidia-h100-sxm");
});

test("no model or hardware: words stay for view search", () => {
  const p = ask("so sánh");
  assert.deepEqual([p.models.length, p.hw.length], [0, 0]);
  assert.deepEqual(p.rest, ["so", "sánh"]);
});

test("context in millions of tokens", () => {
  assert.equal(ask("deepseek v4 flash h100 1m").ctx, 2 ** 20);
});

test("compare: one card per card named, in the order written, no near-namesake", () => {
  const ids = (s: string) => eachHw(s, hardware).map((x) => x.id);
  assert.deepEqual(ids("So sánh 3090 với 4090"), ["nvidia-rtx-3090", "nvidia-rtx-4090"]);
  assert.deepEqual(ids("4090 vs h100, 32k"), ["nvidia-rtx-4090", "nvidia-h100-sxm"]);
  assert.deepEqual(ids("so sánh 4090 và 4090"), ["nvidia-rtx-4090"]);
});

test("GPU counts: every way the count is written, and per card when comparing", () => {
  for (const s of ["2x3090", "2x 3090", "2 x 3090", "2 × RTX 3090", "2×3090", "rtx 3090 x2", "3090 ×2"]) {
    const p = ask(s);
    assert.deepEqual([p.gpus, p.hw[0]], [2, "nvidia-rtx-3090"], s);
  }
  assert.equal(ask("3090").gpus, null);
  assert.deepEqual(eachHw("so sánh 4090 với 2x3090", hardware), [{ id: "nvidia-rtx-4090", n: 1 }, { id: "nvidia-rtx-3090", n: 2 }]);
  assert.deepEqual(eachHw("3090 x2 vs 4090", hardware), [{ id: "nvidia-rtx-3090", n: 2 }, { id: "nvidia-rtx-4090", n: 1 }]);
  assert.deepEqual(eachHw("3090 vs 2 × 3090", hardware), [{ id: "nvidia-rtx-3090", n: 1 }, { id: "nvidia-rtx-3090", n: 2 }]);
});

test("a model size such as 8x7B is not a GPU count", () => {
  const p = parseAsk("mixtral 8x7b 4090", [{ id: "mistralai/Mixtral-8x7B-v0.1" }, { id: "Qwen/Qwen3.6-27B" }], hardware, []);
  assert.equal(p.gpus, null);
  assert.equal(p.models[0], "mistralai/Mixtral-8x7B-v0.1");
  assert.equal(p.hw[0], "nvidia-rtx-4090");
});

test("a question about hardware alone names no model (the reverse search opens on it)", () => {
  const models = [{ id: "microsoft/Sentiment-Analysis-7B" }, { id: "Qwen/Qwen3.6-27B" }];
  const hardware = [{ id: "nvidia-rtx-4090", name: "NVIDIA GeForce RTX 4090" }];
  for (const s of ["RTX 4090 chạy được gì?", "What runs on an RTX 4090?", "máy tôi 4090 chạy model nào"]) {
    const p = parseAsk(s, models, hardware, ["Q4_K_M"]);
    assert.deepEqual(p.models, [], s);
    assert.deepEqual(p.hw, ["nvidia-rtx-4090"], s);
  }
});

test("the cards of a question are one machine's GPUs; a comparison or a single GPU is not", () => {
  const mix = (s: string, max = 8) => gpusOf(s, hardware, [], max);
  assert.deepEqual(mix("qwen 27b trên 3090 + 4090"), ["nvidia-rtx-3090", "nvidia-rtx-4090"]);
  assert.deepEqual(mix("2x3090 và 4090 chạy được gì"), ["nvidia-rtx-3090", "nvidia-rtx-3090", "nvidia-rtx-4090"]);
  assert.deepEqual(mix("4090 and 3090 x2"), ["nvidia-rtx-4090", "nvidia-rtx-3090", "nvidia-rtx-3090"]);
  assert.deepEqual(mix("4x4090 + 3090", 4), ["nvidia-rtx-4090", "nvidia-rtx-4090", "nvidia-rtx-4090", "nvidia-rtx-4090"]);
  for (const s of ["so sánh 3090 với 4090", "3090 vs 4090", "4090 hay 3090?", "4090 or 3090", "4090 hoặc 3090", "so sánh 4090 và 4090", "qwen 27b 4090"]) assert.equal(mix(s), null, s);
  // The same card twice is a count, as "2x3090"; a mix needs two different cards.
  assert.deepEqual(mix("qwen 27b 3090 + 3090"), ["nvidia-rtx-3090", "nvidia-rtx-3090"]);
  assert.deepEqual(mix("2x3090"), mix("3090 + 3090"));
  assert.deepEqual(mix("3090 + 3090 + 4090"), ["nvidia-rtx-3090", "nvidia-rtx-3090", "nvidia-rtx-4090"]);
  assert.equal(isMix(mix("3090 + 3090")), false);
  assert.equal(isMix(mix("3090 + 3090 + 4090")), true);
  assert.equal(isMix(null), false);
});

test("card qualifiers join the number before them, on the real hardware list", () => {
  const dir = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "data", "hardware");
  const all = readdirSync(dir).filter((f) => f.endsWith(".json")).map((f) => JSON.parse(readFileSync(join(dir, f), "utf8")) as { id: string; name: string });
  const ids = (s: string) => eachHw(s, all).map((x) => `${x.n}×${x.id}`);
  assert.deepEqual(ids("gemma 4 31b 3090 and 4060 ti 16gb"), ["1×nvidia-rtx-3090", "1×nvidia-rtx-4060-ti-16gb"]);
  assert.deepEqual(ids("so sánh 7900 xtx với 7900 xt"), ["1×amd-rx-7900-xtx", "1×amd-rx-7900-xt"]);
  assert.deepEqual(ids("2x4060 ti 16gb + 3090 x2"), ["2×nvidia-rtx-4060-ti-16gb", "2×nvidia-rtx-3090"]);
  // A word the card's name lacks stays out of it; a memory size alone is no card.
  assert.deepEqual(ids("3090 max context 16gb"), ["1×nvidia-rtx-3090"]);
  assert.deepEqual(ids("3090 4090"), ["1×nvidia-rtx-3090", "1×nvidia-rtx-4090"]);
});
