import { test } from "node:test";
import assert from "node:assert/strict";
import { deviceMemory, splitLayers } from "../src/split.ts";

test("ngl 0 keeps every layer and the output on the CPU", () => {
  const s = splitLayers(4, 0, [1]);
  assert.deepEqual(s, { layers: ["cpu", "cpu", "cpu", "cpu"], output: "cpu" });
});

test("ngl = n_layer leaves the first layer on the CPU, since the output layer counts toward ngl", () => {
  // start = 4 + 1 - 4 = 1: layer 0 stays on CPU, layers 1-3 and the output go to the GPU
  assert.deepEqual(splitLayers(4, 4, [1]), { layers: ["cpu", 0, 0, 0], output: 0 });
});

test("ngl past n_layer + 1 puts everything on the GPUs; even split of 3 layers + output over 2 GPUs", () => {
  // act = 4, positions 0, .25, .5, .75 against points [.5, 1]
  assert.deepEqual(splitLayers(3, 99, [1, 1]), { layers: [0, 0, 1], output: 1 });
});

test("a zero share gets no layers; all-zero shares fall back to an even split", () => {
  assert.deepEqual(splitLayers(3, 99, [0, 1]).layers, [1, 1, 1]);
  assert.deepEqual(splitLayers(3, 99, [0, 0]).layers, [0, 0, 1]);
});

test("device KV sums to the whole cache", () => {
  const m = { attention: "gqa" as const, num_hidden_layers: 10, num_attention_heads: 8, num_key_value_heads: 2, head_dim: 64 };
  const d = deviceMemory(m, 8, [1, 3], 1000);
  assert.deepEqual(d.map((x) => x.layers.length), [3, 2, 5]);
  assert.equal(d.reduce((s, x) => s + x.kv_cache_bytes, 0), 10 * 512000);
  assert.deepEqual(d.map((x) => x.has_output), [false, false, true]);
});
