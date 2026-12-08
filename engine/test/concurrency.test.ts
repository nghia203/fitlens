import { test } from "node:test";
import assert from "node:assert/strict";
import { simulateConcurrency, type ConcurrencyInput } from "../src/concurrency.ts";
import { EngineError } from "../src/memory.ts";

// Same shape as data/golden/formula-vllm-qwen3-32b-*.json (hand arithmetic there).
const base: ConcurrencyInput = {
  model: { attention: "gqa", num_hidden_layers: 64, num_attention_heads: 64, num_key_value_heads: 8, head_dim: 128, params_total: 32762123264 },
  weightBpw: 16,
  kvDtype: "bf16",
  memoryGb: 80,
  gpuMemoryUtilization: 0.92,
  users: 10,
  promptTokens: 4000,
  outputTokens: 1000,
  bandwidthGBs: 3350,
  relErr: 0,
};

test("simulateConcurrency: pool, blocks, queue, allocation", () => {
  const r = simulateConcurrency(base);
  assert.equal(r.blockSize, 64);
  assert.equal(r.bytesPerBlock.typical, 16777216);
  assert.equal(r.totalBlocks.typical, 480);
  assert.equal(r.blocksPerUser, 79);
  assert.deepEqual(r.usersServed, { low: 6, typical: 6, high: 6 });
  assert.equal(r.usersQueued.typical, 4);
  assert.equal(r.poolFull, true);
  assert.equal(r.allocation.length, 6);
  assert.deepEqual(r.allocation[5], { user: 5, firstBlock: 395, blocks: 79 });
  assert.equal(r.perUserTps!.typical, 3350e9 / 73388566528);
  assert.equal(r.aggregateTps!.typical, 6 * r.perUserTps!.typical);
});

test("simulateConcurrency: ranges widen with relErr and stay ordered", () => {
  const r = simulateConcurrency({ ...base, relErr: 0.02 });
  for (const k of ["kvPool", "totalBlocks", "usersServed", "usersQueued", "perUserTps", "aggregateTps"] as const) {
    const x = r[k]!;
    assert.ok(x.low <= x.typical && x.typical <= x.high, k);
  }
  assert.ok(r.totalBlocks.low < r.totalBlocks.high);
});

test("simulateConcurrency: model larger than the budget serves nobody", () => {
  const r = simulateConcurrency({ ...base, memoryGb: 60 });
  assert.equal(r.totalBlocks.typical, 0);
  assert.equal(r.usersServed.typical, 0);
  assert.equal(r.usersQueued.typical, 10);
});

test("simulateConcurrency refuses hybrid allocator layouts and llama.cpp dtypes", () => {
  const swa = { ...base.model, attention: "hybrid" as const, sliding_window: 128, num_hidden_layers: 2, layer_types: ["sliding_attention", "full_attention"] };
  assert.throws(() => simulateConcurrency({ ...base, model: swa }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...base.model, num_kv_shared_layers: 4 } }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, kvDtype: "q8_0" }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...base.model, linear_conv_kernel_dim: 4 } }), EngineError);
  const mla = { attention: "mla" as const, num_hidden_layers: 2, kv_lora_rank: 512, qk_rope_head_dim: 64, params_total: 1e9 };
  assert.throws(() => simulateConcurrency({ ...base, model: mla, kvDtype: "fp8" }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...mla, index_head_dim: 128 }, kvDtype: "bf16" }), EngineError);
});
