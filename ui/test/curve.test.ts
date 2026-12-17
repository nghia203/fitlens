// View 2 on a configuration from data/golden (memory-llamacpp-qwen3-6-27b-q8-0-131072x2): crossing point and curve shape.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type Config, type UiData } from "../src/fitbar.ts";
import { buildCurve, maxContext, maxContextText, TITLE } from "../src/curve.ts";
import { fitOnGpus, fitsAt } from "../src/gpugrid.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/memory-llamacpp-qwen3-6-27b-q8-0-131072x2.json");
const model = read("data/models/qwen--qwen3.6-27b.json");
const quant = read("data/quant/llama-cpp-gguf.json");
const src = [{ url: "https://huggingface.co/Qwen/Qwen3.6-27B", retrieved_at: "2026-12-05" }];
const pending = (value: number) => ({ value, method: "file_metadata", status: "provisional", sources: src });
const fields = { params_language: pending(26895998464), linear_conv_kernel_dim: pending(4), linear_num_key_heads: pending(16),
  linear_key_head_dim: pending(128), linear_num_value_heads: pending(48), linear_value_head_dim: pending(128), ...model.fields };
const data: UiData = {
  relErr: { value: 0.25, label: "test", source: "test" },
  models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields }],
  hardware: ["nvidia-rtx-5090", "nvidia-h100-sxm"].map((id) => read(`data/hardware/${id}.json`)),
  quants: [{ id: "Q8_0", measured_on: quant.measured_on, entry: quant.entries.Q8_0 }],
};
const cfg = (hw: string): Config => ({ model: model.id, hw, quant: "Q8_0", kv: golden.input.kv_dtype, ctx: golden.input.context_tokens, seq: golden.input.sequences });
const modelMax: number = fields.max_context.value;

test("view 2 title is the question", () => assert.equal(TITLE(), "Context tối đa là bao nhiêu?"));

for (const hw of ["nvidia-rtx-5090", "nvidia-h100-sxm"]) {
  for (const bound of ["low", "typical", "high"] as const) {
    test(`crossing on ${hw} (${bound}): fits at max, no longer fits one token later`, () => {
      const i = fitInput(data, cfg(hw));
      const n = maxContext(i, bound, modelMax);
      const r = (c: number) => fitMemory({ ...i, contextTokens: c });
      if (n == null) return assert.ok(r(1).used[bound] > r(1).capacityBytes); // weights alone exceed capacity at this edge
      assert.ok(r(n).used[bound] <= r(n).capacityBytes);
      if (n < modelMax) {
        assert.ok(r(n + 1).used[bound] > r(n + 1).capacityBytes);
        // verdict form of the same statement, for the optimistic edge
        if (bound === "low") { assert.notEqual(r(n).verdict, "no_fit"); assert.equal(r(n + 1).verdict, "no_fit"); }
      } else assert.equal(n, modelMax);
    });
  }
}

test("view 2 snapshot on RTX 5090: KV linear, weights and recurrent state flat, crossings ordered", () => {
  const c = buildCurve(fitInput(data, cfg("nvidia-rtx-5090")), modelMax);
  assert.equal(c.max.capped, false);
  assert.equal(c.max.high, null); // weights' upper edge (33 GB) alone exceeds 32 GB
  assert.ok(c.max.typical! < c.max.low!);
  const first = c.points[0], last = c.points[c.points.length - 1];
  assert.equal(first.weights, last.weights);
  assert.equal(first.recurrent, last.recurrent);
  assert.ok(last.recurrent > 0);
  const kvPerToken = (pt: typeof last) => pt.kv / pt.ctx;
  assert.ok(Math.abs(kvPerToken(last) - kvPerToken(c.points[10])) / kvPerToken(last) < 1e-3);
});

test("view 2 on H100: memory is not the limit, capped at model max_context", () => {
  const c = buildCurve(fitInput(data, cfg("nvidia-h100-sxm")), modelMax);
  assert.equal(c.max.capped, true);
  assert.equal(c.xMax, modelMax);
});

test("view 2 on identical GPUs: the max context fits the sum and every GPU, one token more does not", () => {
  // Capacity cut to 17 GB a card so two cards run out of room inside the model's max_context (low and typical; high is null).
  const i = { ...fitInput(data, cfg("nvidia-rtx-5090")), memoryGb: 17 };
  const at = (c: number) => fitOnGpus({ ...i, contextTokens: c }, 2);
  assert.equal(maxContext(i, "high", modelMax, 2), null);
  for (const b of ["low", "typical"] as const) {
    const m = maxContext(i, b, modelMax, 2);
    assert.ok(m != null && m < modelMax, `${b}: ${m}`);
    assert.ok(fitsAt(at(m), b) && !fitsAt(at(m + 1), b), b);
    assert.ok(m > (maxContext(i, b, modelMax) ?? 0), `${b}: two cards hold more than one`);
  }
  // A GPU fills before the sum meets the capacity (the split is never perfectly even): the sum still has room one token past the max.
  const m = maxContext(i, "typical", modelMax, 2)!;
  assert.ok(fitMemory({ ...i, contextTokens: m + 1 }).used.typical <= at(1).fit.capacityBytes);
  const c = buildCurve(i, modelMax, 2);
  assert.equal(c.max.typical, m);
  assert.equal(c.at.capacityBytes, 2 * fitMemory(i).capacityBytes);
  for (const p of c.points) assert.deepEqual(p.used, fitMemory({ ...i, contextTokens: p.ctx }).used); // the chart plots sums
});

test("headline when only the optimistic end of the band fits (typical is null)", () => {
  const max = { low: 17306, typical: null, high: null, capped: false, modelMax: 262144 } as unknown as Parameters<typeof maxContextText>[0];
  const t = maxContextText(max);
  assert.equal(t.verdict, "tight");
  assert.doesNotMatch(t.text, /null/);
  assert.match(t.text, /16\.9K token/);
});
