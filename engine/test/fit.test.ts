import { test } from "node:test";
import assert from "node:assert/strict";
import { fitMemory, type FitInput } from "../src/fit.ts";
import { EngineError } from "../src/memory.ts";

// Synthetic shape: 1e9 params at 8 bpw = 1e9 bytes; KV = 2*1*64*2 bytes * 1000 tokens * 2 layers = 512000.
const base: FitInput = {
  model: { attention: "gqa", num_hidden_layers: 2, num_key_value_heads: 1, head_dim: 64, params_total: 1e9 },
  weightBpw: 8,
  kvDtype: "f16",
  contextTokens: 1000,
  sequences: 1,
  memoryGb: 2,
  relErr: 0.1,
};

test("fitMemory sums weights and KV and ranges them", () => {
  const r = fitMemory(base);
  assert.equal(r.weights.typical, 1e9);
  assert.equal(r.kv.typical, 512000);
  assert.equal(r.used.typical, 1e9 + 512000);
  assert.equal(r.capacityBytes, 2e9);
  assert.equal(r.free.typical, 2e9 - r.used.typical);
  assert.equal(r.free.low, 2e9 - r.used.high);
  assert.equal(r.verdict, "fits");
});

test("fitMemory verdict uses low/high band", () => {
  assert.equal(fitMemory({ ...base, memoryGb: 1.05 }).verdict, "tight"); // low < cap < high
  assert.equal(fitMemory({ ...base, memoryGb: 0.8 }).verdict, "no_fit");
  assert.equal(fitMemory({ ...base, memoryGb: 2, gpuMemoryFraction: 0.5 }).verdict, "tight");
});

test("fitMemory rejects bad input", () => {
  assert.throws(() => fitMemory({ ...base, memoryGb: 0 }), EngineError);
  assert.throws(() => fitMemory({ ...base, relErr: 1 }), EngineError);
  assert.throws(() => fitMemory({ ...base, model: { ...base.model, params_total: undefined } }), EngineError);
});

test("fitMemory adds the recurrent state of linear-attention layers; null when sizes are unknown", () => {
  const hybrid = { ...base.model, attention: "hybrid" as const, layer_types: ["linear_attention", "full_attention"] };
  const noSizes = fitMemory({ ...base, model: hybrid });
  assert.equal(noSizes.recurrent, null);
  assert.equal(noSizes.used.typical, 1e9 + 256000); // one full-attention layer of KV
  const sized = { ...hybrid, linear_conv_kernel_dim: 4, linear_num_key_heads: 1, linear_key_head_dim: 2, linear_num_value_heads: 2, linear_value_head_dim: 2 };
  const r = fitMemory({ ...base, model: sized, sequences: 2 });
  assert.equal(r.recurrent?.typical, 32 * 4 * 2);
  assert.equal(r.used.typical, 1e9 + 256000 * 2 + 256);
  assert.equal(fitMemory(base).recurrent?.typical, 0);
});

test("fitMemory takes a relErr per part; used adds the parts' bounds", () => {
  const r = fitMemory({ ...base, relErr: { weights: 0.05, kv: 0, recurrent: 0 } });
  assert.equal(r.kv.low, r.kv.typical);
  assert.equal(r.weights.high, r.weights.typical * 1.05);
  assert.equal(r.used.high, r.weights.high + r.kv.high);
  assert.throws(() => fitMemory({ ...base, relErr: { weights: 1, kv: 0, recurrent: 0 } }), EngineError);
});

test("fitMemory passes nUbatch to sliding layers (llama.cpp padded SWA cache)", () => {
  const m = { ...base.model, sliding_window: 128 }; // every layer sliding, 256 bytes/token/layer
  assert.equal(fitMemory({ ...base, model: m }).kv.typical, 2 * 256 * 128);
  assert.equal(fitMemory({ ...base, model: m, nUbatch: 512 }).kv.typical, 2 * 256 * 768); // pad256(min(1000, 640))
});

test("fitMemory counts only GPU-resident weights when the placement is known", () => {
  // Tied model, 2 layers of 4e8, embedding 1e8 (copied to the GPU as the output), PLE table 1e8 (CPU only), norm 0.
  const model = { ...base.model, params_total: 1e9, params_per_layer: [4e8, 4e8], params_embedding: 1e8,
    params_embedding_per_layer: 1e8, params_output: 0, tie_word_embeddings: true };
  const r = fitMemory({ ...base, model });
  assert.equal(r.gpuWeightsExact, true);
  assert.equal(r.weights.typical, 9e8); // layers 8e8 + embedding copy 1e8
  assert.equal(r.cpuWeights!.typical, 2e8); // embedding + PLE table
  const untied = fitMemory({ ...base, model: { ...model, tie_word_embeddings: false, params_output: 1e8, params_total: 1.1e9 } });
  assert.equal(untied.weights.typical, 9e8); // layers 8e8 + lm_head 1e8; embedding stays on the CPU
  assert.equal(fitMemory(base).gpuWeightsExact, false); // no placement params: whole model, as before
  assert.equal(fitMemory(base).cpuWeights, null);
});
