import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { activeParams, kvCacheBytes, layerMemory, mtpKvBytes, LLAMA_DEFAULT_N_UBATCH, recurrentStateBytes, weightParams, weightsBytes, decodeTps, decodeUpperBoundTps, EngineError, type ModelShape } from "../src/memory.ts";

const here = dirname(fileURLToPath(import.meta.url));
const goldenDir = join(here, "..", "..", "data", "golden");

// Every verified formula case in data/golden must pass.
for (const file of readdirSync(goldenDir).filter((f) => f.endsWith(".json"))) {
  const c = JSON.parse(readFileSync(join(goldenDir, file), "utf8"));
  if (c.kind !== "formula" || c.status !== "verified") continue;
  test(`golden ${c.id}`, () => {
    const i = c.input;
    const metrics: Record<string, () => number> = {
      kv_cache_bytes: () => kvCacheBytes(i.model, i.context_tokens, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch),
      weights_bytes: () => weightsBytes(weightParams(i.model, i.include_mtp ?? false), i.weight_bpw),
      recurrent_state_bytes: () => recurrentStateBytes(i.model, i.sequences ?? 1),
      active_weights_bytes: () => weightsBytes(activeParams(i.model), i.weight_bpw),
      decode_tokens_per_s: () => decodeTps(weightsBytes(activeParams(i.model), i.weight_bpw),
        kvCacheBytes(i.model, i.context_tokens, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch), i.bandwidth_gbs, i.decode_fit),
    };
    const compute = metrics[c.expected.metric];
    assert.ok(compute, `${c.id}: metric ${c.expected.metric} has no engine function in this test`);
    const got = compute();
    const errPct = (Math.abs(got - c.expected.value) / c.expected.value) * 100;
    assert.ok(errPct <= c.tolerance_pct, `${c.id}: got ${got}, expected ${c.expected.value} (${errPct.toFixed(4)}%)`);
  });
}

test("head_dim is never inferred", () => {
  assert.throws(
    () => kvCacheBytes({ attention: "gqa", num_hidden_layers: 2, num_attention_heads: 8, num_key_value_heads: 2 }, 128),
    EngineError,
  );
});

test("weights: Q4_K_M on 8B params", () => {
  // 8e9 * 4.8944 / 8 bytes
  assert.equal(weightsBytes(8e9, 4.8944), 4.8944e9);
});

test("decode upper bound is bandwidth / bytes per token", () => {
  assert.equal(decodeUpperBoundTps(4e9, 0, 800), 200);
});

test("MoE: active params, never params_total as a fallback", () => {
  const moe: ModelShape = { attention: "gqa", num_hidden_layers: 48, num_experts: 128, params_total: 30e9 };
  assert.throws(() => activeParams(moe), EngineError);
  assert.equal(activeParams({ ...moe, params_active: 3e9 }), 3e9);
  assert.equal(activeParams({ attention: "gqa", num_hidden_layers: 2, params_total: 8e9 }), 8e9);
});

test("linear-attention layers hold no KV; unknown layer types are refused", () => {
  const base = { attention: "hybrid" as const, num_hidden_layers: 4, num_key_value_heads: 2, head_dim: 8 };
  const lt = ["linear_attention", "linear_attention", "linear_attention", "full_attention"];
  assert.equal(kvCacheBytes({ ...base, layer_types: lt }, 10), 1 * 2 * 2 * 8 * 2 * 10);
  assert.throws(() => kvCacheBytes({ ...base, layer_types: [...lt.slice(0, 3), "conv"] }, 10), EngineError);
});

test("DSA indexer key: kv dtype by default (llama.cpp), fp8 + fp32 scale per 128 for vLLM", () => {
  const m = { attention: "mla" as const, num_hidden_layers: 2, kv_lora_rank: 4, qk_rope_head_dim: 2, index_head_dim: 256 };
  assert.equal(kvCacheBytes(m, 10), 2 * (6 + 256) * 2 * 10);
  assert.equal(kvCacheBytes(m, 10, 1, "bf16", "fp8_block128"), 2 * (6 * 2 + 256 + 2 * 4) * 10);
  assert.throws(() => kvCacheBytes({ ...m, index_head_dim: 100 }, 10, 1, "f16", "fp8_block128"), EngineError);
});

test("recurrent state: zero without linear layers, refuses missing Gated DeltaNet sizes", () => {
  const dense: ModelShape = { attention: "gqa", num_hidden_layers: 2, num_key_value_heads: 1, head_dim: 64 };
  assert.equal(recurrentStateBytes(dense, 4), 0);
  const hybrid: ModelShape = { ...dense, attention: "hybrid", layer_types: ["linear_attention", "full_attention"] };
  assert.throws(() => recurrentStateBytes(hybrid), EngineError);
  const sized = { ...hybrid, linear_conv_kernel_dim: 4, linear_num_key_heads: 1, linear_key_head_dim: 2, linear_num_value_heads: 2, linear_value_head_dim: 2 };
  // conv 3*(4+4)=24, delta 2*4=8 -> 32 f32 values per sequence
  assert.equal(recurrentStateBytes(sized, 2), 32 * 4 * 2);
});

test("GGUF weights: params_language over params_total, MTP only when asked and known", () => {
  assert.equal(weightParams({ attention: "gqa", num_hidden_layers: 1, params_total: 10 }), 10);
  const mm: ModelShape = { attention: "gqa", num_hidden_layers: 1, params_total: 10, params_language: 7 };
  assert.equal(weightParams(mm), 7);
  assert.throws(() => weightParams(mm, true), EngineError);
  assert.equal(weightParams({ ...mm, params_mtp: 2 }, true), 9);
});

test("layerMemory: per-layer sums equal kvCacheBytes and recurrentStateBytes", () => {
  const goldenCase = JSON.parse(readFileSync(join(goldenDir, "formula-layer-kv-sliding-indexer.json"), "utf8"));
  const m: ModelShape = goldenCase.input.model;
  for (const [dtype, idx] of [["f16", undefined], ["q8_0", "fp8_block128"]] as const) {
    const layers = layerMemory(m, 2048, 2, dtype, idx);
    assert.deepEqual(layers.map((l) => [l.kind, l.tokens_cached]), [["linear", 0], ["sliding", 512], ["full", 2048], ["linear", 0]]);
    assert.equal(layers.reduce((s, l) => s + l.kv_cache_bytes, 0), kvCacheBytes(m, 2048, 2, dtype, idx));
    assert.equal(layers.reduce((s, l) => s + (l.recurrent_state_bytes ?? NaN), 0), recurrentStateBytes(m, 2));
  }
  // Golden values (candidate cases, hand-computed in their notes).
  const layers = layerMemory(m, 2048, 2);
  assert.equal(layers[1].kv_cache_bytes, 786432);
  assert.equal(layers[0].recurrent_state_bytes, 11264);
  // Missing Gated DeltaNet sizes: null on linear layers, attention layers still sized.
  const { linear_conv_kernel_dim: _k, ...noSizes } = m;
  const partial = layerMemory(noSizes, 2048, 2);
  assert.equal(partial[0].recurrent_state_bytes, null);
  assert.equal(partial[2].recurrent_state_bytes, 0);
  assert.equal(partial[2].kv_cache_bytes, 3145728);
});

test("gemma4: full layers use global head size / heads, KV-shared layers cache nothing", () => {
  const m: ModelShape = { attention: "hybrid", num_hidden_layers: 4, num_key_value_heads: 4, head_dim: 2, global_head_dim: 8,
    num_global_key_value_heads: 1, attention_k_eq_v: true, num_kv_shared_layers: 2, sliding_window: 3,
    layer_types: ["sliding_attention", "full_attention", "sliding_attention", "full_attention"] };
  // f16, 10 tokens: sliding 2*4*2*2 bytes * 3 tokens = 96; full 2*1*8*2 * 10 = 320; layers 2, 3 shared = 0
  assert.deepEqual(layerMemory(m, 10).map((l) => l.kv_cache_bytes), [96, 320, 0, 0]);
  assert.equal(kvCacheBytes({ ...m, attention_k_eq_v: false }, 10), 96 + 2 * 4 * 8 * 2 * 10);
  assert.throws(() => kvCacheBytes({ ...m, num_kv_shared_layers: 4 }, 10), EngineError);
});

test("deepseek-v4 compressed attention: per-layer cells, compressor state, refusals", () => {
  // Same shape as data/golden/formula-layer-kv-compressed-csa.json.
  const m: ModelShape = { attention: "compressed", num_hidden_layers: 4, num_key_value_heads: 1, head_dim: 512,
    sliding_window: 128, index_head_dim: 128, compress_ratios: [0, 4, 128, 4] };
  const ub = LLAMA_DEFAULT_N_UBATCH;
  assert.deepEqual(layerMemory(m, 300, 2, "f16", "f16", ub).map((l) => l.kv_cache_bytes), [1048576, 1703936, 1572864, 1703936]);
  // n_ubatch 2048: raw window pad256(min(4096, 128 + 2048)) = 2304 cells.
  assert.equal(layerMemory(m, 4096, 1, "f16", "f16", 2048)[0].tokens_cached, 2304);
  assert.equal(recurrentStateBytes(m, 2), 2 * (2 * 81920 + 524288));
  assert.throws(() => kvCacheBytes(m, 300), /n_ubatch is required/);
  assert.throws(() => kvCacheBytes({ ...m, compress_ratios: [0, 4, 128] }, 300, 1, "f16", "f16", ub), EngineError);
  assert.throws(() => kvCacheBytes({ ...m, compress_ratios: [0, 4, 64, 4] }, 300, 1, "f16", "f16", ub), EngineError);
  assert.throws(() => kvCacheBytes({ ...m, index_head_dim: undefined }, 300, 1, "f16", "f16", ub), EngineError);
});

test("deepseek-v4.1 compressed attention: only kv source layers own compressed cells and state", () => {
  // 5 layers: ratio 2 sources 1 (read by 2), ratio 1 source 3 (read by 4); 300 tokens, 1 sequence, f16.
  const m: ModelShape = { attention: "compressed", num_hidden_layers: 5, num_key_value_heads: 1, head_dim: 512,
    sliding_window: 128, index_head_dim: 128, compress_ratios: [0, 2, 2, 1, 1, 0], kv_source_layer_ids: [1, 3] };
  const ub = LLAMA_DEFAULT_N_UBATCH;
  const raw = 512 * 512 * 2; // pad256(min(300, 640)) = 512 cells
  assert.deepEqual(layerMemory(m, 300, 1, "f16", "f16", ub).map((l) => l.kv_cache_bytes),
    [raw, raw + 256 * 640 * 2, raw, raw + 512 * 640 * 2, raw]);
  assert.equal(recurrentStateBytes(m, 2), 2 * (2 * 2 * 512 * 4 + 2 * 1 * 512 * 4));
  assert.throws(() => kvCacheBytes({ ...m, kv_source_layer_ids: [3] }, 300, 1, "f16", "f16", ub), /without a kv source/);
  assert.throws(() => kvCacheBytes({ ...m, kv_source_layer_ids: [1] }, 300, 1, "f16", "f16", ub), /without a kv source/);
  assert.throws(() => kvCacheBytes({ ...m, compress_ratios: [0, 4, 4, 1, 1] }, 300, 1, "f16", "f16", ub), /not supported/);
  assert.throws(() => kvCacheBytes({ ...m, index_head_dim: undefined }, 300, 1, "f16", "f16", ub), EngineError);
});

test("llama.cpp SWA padding: n_ubatch switches sliding layers to llama_kv_cache_iswa cells", () => {
  // gpt-oss-20b shape: 12 sliding + 12 full, 2048 bytes/token/layer at f16, window 128.
  const m: ModelShape = { attention: "hybrid", num_hidden_layers: 24, num_key_value_heads: 8, head_dim: 64, sliding_window: 128,
    layer_types: Array.from({ length: 24 }, (_, i) => (i % 2 ? "full_attention" : "sliding_attention")) };
  const MiB = 1 << 20;
  assert.equal(kvCacheBytes(m, 4096), 12 * 2048 * (4096 + 128)); // absent: idealised min(context, window)
  assert.equal(kvCacheBytes(m, 4096, 1, "f16", "f16", 512), (96 + 18) * MiB); // #19981: 768 cells
  assert.equal(kvCacheBytes(m, 4096, 4, "f16", "f16", 512), (384 + 24) * MiB); // #18996: unified, 128 x 4 + 512 = 1024 cells
  const sl = layerMemory(m, 4096, 4, "f16", "f16", 512)[0];
  assert.equal(sl.tokens_cached, 256); // 1024 cells shared by 4 sequences
  assert.equal(layerMemory(m, 100, 1, "f16", "f16", 512)[0].tokens_cached, 256); // pad256(min(100, 640))
  assert.equal(layerMemory(m, 100, 1, "f16", "f16", 512)[1].tokens_cached, 100); // full layers unchanged
  assert.throws(() => kvCacheBytes(m, 4096, 1, "f16", "f16", 0), EngineError);
});

test("nemotron_h: Mamba2 state per layer, ffn layers cache nothing, sizes required", () => {
  // Tiny shape: d_inner = 2 * 4 = 8, conv (3 - 1) * (8 + 2 * 1 * 2) = 24, ssm 2 * 8 = 16 -> 40 elements * 4 B = 160 B per sequence.
  const m: ModelShape = {
    attention: "hybrid", num_hidden_layers: 4, num_key_value_heads: 1, head_dim: 4,
    layer_types: ["mamba", "moe", "attention", "mlp"],
    mamba_num_heads: 2, mamba_head_dim: 4, ssm_state_size: 2, conv_kernel: 3, n_groups: 1,
  };
  const layers = layerMemory(m, 10, 3);
  assert.deepEqual(layers.map((l) => l.kind), ["linear", "ffn", "full", "ffn"]);
  assert.deepEqual(layers.map((l) => l.recurrent_state_bytes), [480, 0, 0, 0]);
  assert.deepEqual(layers.map((l) => l.kv_cache_bytes), [0, 0, 2 * 4 * 2 * 10 * 3, 0]);
  assert.equal(recurrentStateBytes(m, 3), 480);
  const { n_groups: _, ...noGroups } = m;
  assert.equal(layerMemory(noGroups, 10, 1)[0].recurrent_state_bytes, null);
  assert.throws(() => recurrentStateBytes(noGroups), /mamba layers need/);
  const { layer_types: __, ...noTypes } = m;
  assert.throws(() => kvCacheBytes(noTypes, 10), /without layer_types/);
});

test("DSA: shared-indexer layers cache no indexer keys; a KV-shared layer still owns its indexer", () => {
  const m: ModelShape = { attention: "mla", num_hidden_layers: 3, kv_lora_rank: 6, qk_rope_head_dim: 2, index_head_dim: 4,
    layer_types: Array(3).fill("indexed_attention"), indexer_types: ["full", "shared", "full"], kv_source_layers: [0, 1, 0] };
  assert.deepEqual(layerMemory(m, 10).map((l) => l.kv_cache_bytes), [(8 + 4) * 20, 8 * 20, 4 * 20]);
  assert.throws(() => kvCacheBytes({ ...m, indexer_types: ["full"] }, 10), EngineError);
  assert.throws(() => kvCacheBytes({ ...m, kv_source_layers: [0] }, 10), EngineError);
});

test("mtpKvBytes: GLM5-Next draft head = one DSA layer with indexer (golden formula-glm5-next-mtp-kv); 0 without NextN; other archs throw", () => {
  const g = JSON.parse(readFileSync(join(goldenDir, "formula-glm5-next-mtp-kv-llamacpp-f16-262k.json"), "utf8"));
  const m = g.input.model as ModelShape;
  assert.equal(mtpKvBytes(m, g.input.context_tokens, 1, "f16"), g.expected.value);
  assert.equal(mtpKvBytes({ ...m, num_nextn_predict_layers: 0 }, 4096), 0);
  assert.throws(() => mtpKvBytes({ ...m, index_kpool: undefined }, 4096), EngineError);
});
