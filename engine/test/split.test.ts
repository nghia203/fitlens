import { test } from "node:test";
import assert from "node:assert/strict";
import { deviceMemory, deviceWeights, splitLayers } from "../src/split.ts";
import { weightParams, weightsBytes } from "../src/memory.ts";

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

const per = Array.from({ length: 10 }, (_, i) => (i + 1) * 1e6);
const shape = { attention: "gqa" as const, num_hidden_layers: 10, num_attention_heads: 8, num_key_value_heads: 2, head_dim: 64 };
const untied = { ...shape, params_per_layer: per, params_embedding: 5e6, params_output: 6e6, tie_word_embeddings: false, params_total: 66e6 };

test("device weights sum to the whole model for any split (untied)", () => {
  for (const [ngl, ts] of [[0, [1]], [8, [1, 3]], [11, [1, 1, 1]], [99, [0, 2]], [5, [3, 1]]] as [number, number[]][]) {
    const d = deviceWeights(untied, ngl, ts, 4.5)!;
    const sum = d.reduce((s, x) => s + x.weights_bytes, 0);
    assert.ok(Math.abs(sum - weightsBytes(weightParams(untied), 4.5)) < 1e-6, `ngl=${ngl} ts=${ts}`);
  }
});

test("tied embeddings: a GPU output layer holds a second copy of the embedding, a CPU one does not", () => {
  const tied = { ...untied, params_output: 4096, tie_word_embeddings: true, params_total: 55e6 + 5e6 + 4096 };
  const whole = weightsBytes(weightParams(tied), 4.5);
  const sum = (ngl: number) => deviceWeights(tied, ngl, [1, 3], 4.5)!.reduce((s, x) => s + x.weights_bytes, 0);
  assert.equal(sum(8), whole + (5e6 * 4.5) / 8);
  assert.equal(sum(0), whole);
});

test("device weights are null without per-layer counts and refuse inconsistent ones", () => {
  assert.equal(deviceWeights({ ...shape, params_total: 66e6 }, 8, [1, 3], 4.5), null);
  assert.equal(deviceWeights({ ...untied, tie_word_embeddings: undefined }, 8, [1, 3], 4.5), null);
  assert.throws(() => deviceWeights({ ...untied, params_total: 67e6 }, 8, [1, 3], 4.5));
  assert.throws(() => deviceWeights({ ...untied, params_per_layer: per.slice(1) }, 8, [1, 3], 4.5));
});
