// View 3 tests; configuration from data/golden (memory-llamacpp-qwen3-6-27b-q8-0-131072x2).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type Config, type UiData } from "../src/fitbar.ts";
import { axes, buildMatrix, cellConfig, gridInputs, SYMBOL, TITLE } from "../src/matrix.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/memory-llamacpp-qwen3-6-27b-q8-0-131072x2.json");
const profile = read("data/models/qwen--qwen3.6-27b.json");
const quant = read("data/quant/llama-cpp-gguf.json");

// Same stand-ins as fitbar.test.ts for fields the profile may not have yet; the profile's own fields win.
const src = [{ url: `https://huggingface.co/Qwen/Qwen3.6-27B/tree/${profile.revision}`, retrieved_at: "2026-12-05" }];
const pending = (value: number) => ({ value, method: "file_metadata", status: "provisional", sources: src });
const model = { ...profile, fields: {
  params_language: pending(26895998464), linear_conv_kernel_dim: pending(4), linear_num_key_heads: pending(16),
  linear_key_head_dim: pending(128), linear_num_value_heads: pending(48), linear_value_head_dim: pending(128),
  ...profile.fields,
} };
const data: UiData = {
  relErr: { value: 0.25, label: "sai số theo cổng, chưa đo", source: "test" },
  models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }],
  hardware: ["nvidia-rtx-5090", "nvidia-h100-sxm"].map((id) => read(`data/hardware/${id}.json`)),
  quants: Object.entries(quant.entries).map(([id, entry]) => ({ id, measured_on: quant.measured_on, entry: entry as never })),
};
const HW = ["nvidia-rtx-5090", "nvidia-h100-sxm"];
const cfg = (hw: string): Config => ({ model: golden.input.model.ref, hw, quant: "", kv: golden.input.kv_dtype, ctx: 0, seq: golden.input.sequences });
const matrix = (hw: string) => buildMatrix(data, cfg(hw), gridInputs(data, cfg(hw)).map(fitMemory), "GiB");

test("grid has one row per quant with bpw and one column per context step up to max_context", () => {
  const m = matrix(HW[0]);
  const max = model.fields.max_context.value;
  assert.equal(m.title, TITLE());
  assert.equal(m.quants.length, Object.keys(quant.entries).length);
  assert.deepEqual(m.contexts, axes(data, cfg(HW[0])).contexts);
  assert.ok(m.contexts.every((n) => n <= max) && m.contexts.length > 1);
  assert.equal(m.cells.length, m.quants.length);
  assert.ok(m.cells.every((row) => row.length === m.contexts.length));
});

test("golden cell Q8_0 x 131072 x 2 seq matches a direct fitMemory call", () => {
  for (const hw of HW) {
    const m = matrix(hw);
    const c = m.cells[m.quants.indexOf("Q8_0")][m.contexts.indexOf(golden.input.context_tokens)];
    const direct = fitMemory(fitInput(data, cellConfig(cfg(hw), "Q8_0", golden.input.context_tokens)));
    assert.equal(c.verdict, direct.verdict);
    assert.equal(c.symbol, SYMBOL[direct.verdict]);
    assert.equal(c.uncertain, direct.verdict === "tight");
    assert.equal(c.unverified, true); // Q8_0 bpw is provisional
  }
  const m = matrix(HW[0]); // snapshot: 32 GB card, Q8_0 weights alone sit inside the error band
  assert.equal(m.cells[m.quants.indexOf("Q8_0")][m.contexts.indexOf(131072)].verdict, "tight");
});

test("monotonic: a larger context never fits when a smaller one does not", () => {
  const rank = { fits: 0, tight: 1, no_fit: 2 };
  for (const hw of HW) {
    for (const row of matrix(hw).cells) {
      for (let j = 1; j < row.length; j++) assert.ok(rank[row[j].verdict] >= rank[row[j - 1].verdict], `${row[j].quant} ${row[j].ctx}`);
    }
  }
});

test("every cell carries formula, inputs and sources for the click panel", () => {
  const c = matrix(HW[0]).cells[0][0];
  assert.ok(c.details.weights.formula && c.details.kv.inputs.length > 0);
  assert.ok(c.details.free.inputs[0].sources?.[0].url.startsWith("https://"));
});
