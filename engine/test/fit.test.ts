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
