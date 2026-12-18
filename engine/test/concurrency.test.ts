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
  users: 15,
  promptTokens: 4000,
  outputTokens: 1000,
  bandwidthGBs: 3350,
  relErr: 0,
};

test("simulateConcurrency: pool, blocks, queue, allocation", () => {
  const r = simulateConcurrency(base);
  assert.equal(r.blockSize, 64);
  assert.equal(r.bytesPerBlock.typical, 16777216);
  assert.equal(r.totalBlocks.typical, 803);
  assert.equal(r.blocksPerUser, 79);
  assert.deepEqual(r.usersServed, { low: 10, typical: 10, high: 10 });
  assert.equal(r.usersQueued.typical, 5);
  assert.equal(r.poolFull, true);
  assert.equal(r.allocation.length, 10);
  assert.deepEqual(r.allocation[9], { user: 9, firstBlock: 711, blocks: 79 });
  assert.equal(r.perUserTps!.typical, 3350e9 / 78631446528);
  assert.equal(r.aggregateTps!.typical, 10 * r.perUserTps!.typical);
  // The card's memory is GiB, as vLLM reads it: requested = ceil(80 × 2^30 × 0.92).
  assert.equal(r.requestedBytes, 79027398247);
});

// data/golden/formula-vllm-*-tp*.json hold the hand arithmetic; these pin the rules around it.
test("simulateConcurrency: tensor parallel splits weights and KV heads per GPU", () => {
  assert.deepEqual(simulateConcurrency({ ...base, tensorParallel: 1 }), simulateConcurrency(base));
  assert.ok(!simulateConcurrency(base).notModelled.some((k) => k.startsWith("tp_")));
  const r = simulateConcurrency({ ...base, tensorParallel: 2 });
  assert.equal(r.weights.typical, 65524246528 / 2);
  assert.equal(r.bytesPerBlock.typical, 16777216 / 2); // 4 of the 8 KV heads on each GPU
  assert.equal(r.totalBlocks.typical, 5514);
  assert.deepEqual(r.notModelled.filter((k) => k.startsWith("tp_")), ["tp_replicated_weights", "tp_communication"]);
  // 16 GPUs, 8 KV heads: each GPU keeps a copy of one, so the block stops shrinking at 1 head.
  assert.equal(simulateConcurrency({ ...base, tensorParallel: 16 }).bytesPerBlock.typical, 16777216 / 8);
  // MLA caches one latent shared by all heads: vLLM keeps all of it on every GPU.
  const mla = { attention: "mla" as const, num_hidden_layers: 2, num_attention_heads: 16, kv_lora_rank: 512, qk_rope_head_dim: 64, params_total: 1e9 };
  const one = simulateConcurrency({ ...base, model: mla }), eight = simulateConcurrency({ ...base, model: mla, tensorParallel: 8 });
  assert.equal(eight.bytesPerBlock.typical, one.bytesPerBlock.typical);
  assert.equal(eight.weights.typical, one.weights.typical / 8);
});

test("simulateConcurrency: tensor parallel sizes vLLM refuses", () => {
  assert.throws(() => simulateConcurrency({ ...base, tensorParallel: 3 }), /does not divide num_attention_heads 64/);
  assert.throws(() => simulateConcurrency({ ...base, tensorParallel: 0 }), /tensor_parallel_size must be/);
  // 12 KV heads on 8 GPUs: neither divides the other.
  assert.throws(() => simulateConcurrency({ ...base, model: { ...base.model, num_key_value_heads: 12 }, tensorParallel: 8 }), /num_key_value_heads 12/);
  assert.throws(() => simulateConcurrency({ ...coderNext, model: { ...coderNext.model, linear_num_key_heads: 6 }, tensorParallel: 4 }), /linear_num_key_heads 6/);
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
  assert.equal(r.usersQueued.typical, base.users);
});

// Same shapes as data/golden/formula-vllm-olmo31-* and formula-vllm-qwen3-coder-next-gdn-* (hand arithmetic there).
const olmo: ConcurrencyInput = {
  ...base,
  model: { attention: "hybrid", num_hidden_layers: 64, num_attention_heads: 40, num_key_value_heads: 8, head_dim: 128, sliding_window: 4096,
    layer_types: Array.from({ length: 64 }, (_, i) => (i % 4 === 3 ? "full_attention" : "sliding_attention")), params_total: 32233522176 },
  promptTokens: 8000,
  outputTokens: 2000,
};
const coderNext: ConcurrencyInput = {
  ...base,
  model: { attention: "hybrid", num_hidden_layers: 48, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256,
    layer_types: Array.from({ length: 48 }, (_, i) => (i % 4 === 3 ? "full_attention" : "linear_attention")),
    linear_conv_kernel_dim: 4, linear_num_key_heads: 16, linear_key_head_dim: 128, linear_num_value_heads: 32, linear_value_head_dim: 128,
    torch_dtype: "bfloat16", num_experts: 512, params_total: 79679212800, params_active: 3875124480 },
  weightBpw: 8,
  memoryGb: 141,
  users: 200,
  promptTokens: 8000,
  outputTokens: 2000,
};

test("simulateConcurrency: sliding-window groups free blocks behind the window", () => {
  const r = simulateConcurrency(olmo);
  assert.deepEqual(r.groups.map((g) => [g.kind, g.layers, g.blocksPerUser]), [["full", 16, 157], ["sliding", 16, 65], ["sliding", 16, 65], ["sliding", 16, 65]]);
  assert.equal(r.bytesPerBlock.typical, 4194304);
  assert.equal(r.totalBlocks.typical, 3470);
  assert.equal(r.blocksPerUser, 352);
  assert.equal(r.usersServed.typical, 9);
  // Short requests stay inside the window: every group holds cdiv(tokens, 64).
  assert.equal(simulateConcurrency({ ...olmo, promptTokens: 1000, outputTokens: 0 }).blocksPerUser, 4 * 16);
});

test("simulateConcurrency: Gated DeltaNet raises the block size and holds 1-2 state blocks per group", () => {
  const r = simulateConcurrency(coderNext);
  assert.equal(r.blockSize, 576);
  assert.deepEqual(r.groups.map((g) => [g.kind, g.layers, g.blocksPerUser]), [["full", 12, 18], ["linear", 12, 2], ["linear", 12, 2], ["linear", 12, 2]]);
  assert.equal(r.bytesPerBlock.typical, 14155776);
  assert.equal(r.totalBlocks.typical, 4209);
  assert.equal(r.usersServed.typical, 175);
  assert.equal(r.usersQueued.typical, 25);
  // Decode has not crossed a block boundary past the prompt: only the running state.
  assert.equal(simulateConcurrency({ ...coderNext, promptTokens: 8000, outputTokens: 10 }).groups[1].blocksPerUser, 1);
  const { torch_dtype: _, ...noDtype } = coderNext.model;
  assert.throws(() => simulateConcurrency({ ...coderNext, model: noDtype }), EngineError);
  // fp32 ssm state (Qwen3.5 config mamba_ssm_dtype) doubles the state: 64 * cdiv(2146304, 131072) = 1088.
  assert.equal(simulateConcurrency({ ...coderNext, model: { ...coderNext.model, mamba_ssm_dtype: "float32" } }).blockSize, 1088);
});

test("simulateConcurrency refuses hybrid allocator layouts and llama.cpp dtypes", () => {
  const gemma4 = { ...olmo.model, global_head_dim: 256, num_global_key_value_heads: 2, attention_k_eq_v: true };
  assert.throws(() => simulateConcurrency({ ...olmo, model: gemma4 }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...base.model, num_kv_shared_layers: 4 } }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, kvDtype: "q8_0" }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...base.model, linear_conv_kernel_dim: 4 } }), EngineError);
  const mla = { attention: "mla" as const, num_hidden_layers: 2, kv_lora_rank: 512, qk_rope_head_dim: 64, params_total: 1e9 };
  assert.throws(() => simulateConcurrency({ ...base, model: mla, kvDtype: "fp8" }), EngineError);
  assert.throws(() => simulateConcurrency({ ...base, model: { ...mla, index_head_dim: 128 }, kvDtype: "bf16" }), EngineError);
});

test("simulateConcurrency refuses DeepSeek-V4 compressed attention", () => {
  assert.throws(() => simulateConcurrency({
    model: { attention: "compressed", num_hidden_layers: 2, head_dim: 512, sliding_window: 128, compress_ratios: [0, 128], params_total: 1e9 },
    weightBpw: 16, kvDtype: "bf16", memoryGb: 80, gpuMemoryUtilization: 0.9, users: 1, promptTokens: 10, outputTokens: 10, relErr: 0,
  }), /compressed attention/);
});

test("simulateConcurrency: refuses nemotron_h Mamba2 hybrids (vLLM layout not modelled)", () => {
  const nemotron = { ...base.model, attention: "hybrid" as const, num_hidden_layers: 2, layer_types: ["mamba", "attention"],
    mamba_num_heads: 2, mamba_head_dim: 4, ssm_state_size: 2, conv_kernel: 3, n_groups: 1 };
  assert.throws(() => simulateConcurrency({ ...base, model: nemotron }), /Mamba2/);
});
