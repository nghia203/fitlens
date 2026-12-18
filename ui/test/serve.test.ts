// View 6 on configurations from data/golden: formula-vllm-qwen3-32b-users-queued-h100 and
// formula-vllm-qwen3-32b-decode-per-user-h100 (Qwen3-32B is deprecated, so not in the UI list; read from disk).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { UiData } from "../src/fitbar.ts";
import { buildServe, errorText, fmtCount, serveDetails, serveInput, summary, TITLE, tpChoices, userDetail, vllmSupport, type ServeConfig } from "../src/serve.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const queued = read("data/golden/formula-vllm-qwen3-32b-users-queued-h100.json");
const decode = read("data/golden/formula-vllm-qwen3-32b-decode-per-user-h100.json");
const model = read("data/models/qwen--qwen3-32b.json");
const hw = read("data/hardware/nvidia-h100-sxm.json");
const vllm = read("data/runtimes/vllm.json");
const data: UiData = {
  relErr: { value: { weights: 0.05, kv: 0, recurrent: 0 }, label: "test", source: "test" },
  models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }],
  hardware: [{ id: hw.id, name: hw.name, status: hw.status, fields: hw.fields }],
  quants: [],
  vllm: { version: vllm.versions[0].version, status: vllm.status, settings: vllm.versions[0].settings,
    code_sources: queued.sources.filter((s: { url: string }) => s.url.includes("vllm-project")) },
};
const g = queued.input;
const cfg: ServeConfig = { model: model.id, hw: hw.id, wdtype: "bf16", kv: g.kv_dtype, util: null, block: g.block_size,
  users: g.users, prompt: g.prompt_tokens, output: g.output_tokens };
const s = buildServe(serveInput(data, cfg));

test("view 6 title is the question", () => assert.equal(TITLE(), "Phục vụ được bao nhiêu người?"));

test("view 6 inputs come from data: util default from vllm.json, memory and bandwidth from the hardware record", () => {
  const i = serveInput(data, cfg).main;
  assert.deepEqual([i.gpuMemoryUtilization, i.memoryGb, i.bandwidthGBs, i.weightBpw, i.model.params_total],
    [g.gpu_memory_utilization, g.memory_gb, decode.input.bandwidth_gbs, g.weight_bpw, g.model.params_total]);
});

test("view 6 snapshot: Qwen3-32B on H100 SXM, 15 users x (4000 + 1000) tokens", () => {
  const r = s.r;
  assert.equal(r.totalBlocks.typical, 803);
  assert.equal(r.blocksPerUser, 79);
  assert.equal(r.usersServed.typical, queued.expected.value);
  assert.deepEqual([r.usersServed.typical, r.usersQueued.typical, r.poolFull], [10, 5, true]);
  assert.ok(Math.abs(r.perUserTps!.typical - decode.expected.value) / decode.expected.value < 1e-9);
  assert.equal(r.perUserTps!.typical.toFixed(4), "42.6038");
  assert.equal(r.allocation.length, 10);
  for (const k of ["totalBlocks", "usersServed", "usersQueued", "perUserTps", "aggregateTps"] as const) {
    assert.ok(r[k]!.low <= r[k]!.typical && r[k]!.typical <= r[k]!.high, k);
  }
  // 1 user reads one KV instead of ten: faster.
  assert.ok(s.one.perUserTps!.typical > r.perUserTps!.typical);
  assert.equal(s.curve[0].users, 1);
  // Curve runs past the pool-full point of the range's upper end.
  assert.equal(s.curve.at(-1)!.users, Math.max(cfg.users, Math.floor(r.totalBlocks.high / 79) + 1));
  assert.ok(s.curve.at(-1)!.tps.typical === r.perUserTps!.typical); // flat once the pool is full
  assert.match(summary(data, cfg, s), /^Phục vụ 10 \(\d+ – \d+\) người, 5 \(\d+ – \d+\) phải chờ — dùng dữ liệu chưa xác minh$/);
  assert.equal(userDetail(cfg, s, 1).title, "Người 2: block 80–158 (79 block)");
});

test("view 6 details: formula, inputs and sources for the pool and block size", () => {
  const d = serveDetails(data, cfg, s, "GB");
  const util = d.requested.inputs.find((i) => i.name.startsWith("gpu_memory_utilization mặc định"))!;
  assert.equal(util.value, "0.92");
  assert.equal(util.status, "provisional");
  assert.ok(util.sources?.[0].url);
  const block = d.blocks.inputs.find((i) => i.value.startsWith("block_size mặc định 64"))!;
  assert.ok(block.sources!.some((x) => x.url.endsWith("vllm/config/cache.py")));
  assert.match(d.blocks.formula, /floor\(kv_pool \/ bytes_per_block\) − 1/);
  assert.match(d.served.formula, /ceil\(5000 \/ 64\) = 79/);
  assert.ok(d.tps.inputs.find((i) => i.name === "memory_bandwidth_gbs")?.sources?.length);
  assert.match(d.pool.note!, /Chưa mô hình hoá: đỉnh activation/);
  // vLLM reads the real total: the card's GB are GiB.
  assert.equal(d.requested.formula, "requested = ceil(memory_gb × 2^30 × gpu_memory_utilization)");
  assert.match(d.requested.note!, /81559 MiB/);
});

test("view 6 tensor parallel: 2 × H100, as data/golden/formula-vllm-qwen3-32b-tp2-*.json", () => {
  const tp2 = read("data/golden/formula-vllm-qwen3-32b-tp2-decode-per-user-h100.json");
  const c2 = { ...cfg, tp: 2, users: tp2.input.users };
  const s2 = buildServe(serveInput(data, c2));
  assert.equal(s2.r.totalBlocks.typical, read("data/golden/formula-vllm-qwen3-32b-tp2-pool-blocks-h100.json").expected.value);
  assert.equal(s2.r.usersServed.typical, tp2.input.users); // everyone fits: 5514 blocks, 79 each
  assert.ok(Math.abs(s2.r.perUserTps!.typical - tp2.expected.value) / tp2.expected.value < 1e-9);
  const det = serveDetails(data, c2, s2, "GB");
  assert.match(det.weights.title, /^Trọng số mỗi GPU: /);
  assert.match(det.weights.formula, /× bpw \/ 8 \/ tp;/);
  assert.match(det.blocks.formula, /max\(1, num_key_value_heads \/\/ tp\)/);
  assert.equal(det.blocks.inputs.find((i) => i.name === "tensor_parallel_size")?.value, "2");
  assert.match(det.pool.note!, /all-reduce/);
  // One GPU lists none of it.
  assert.doesNotMatch(serveDetails(data, cfg, s, "GB").pool.note!, /all-reduce|tensor parallel/);
  // 64 attention heads, 8 KV heads: 3, 5, 6, 7 GPUs do not divide them.
  assert.deepEqual(tpChoices(data, model.id, 8), [1, 2, 4, 8]);
  assert.throws(() => buildServe(serveInput(data, { ...cfg, tp: 3 })), (e: Error) => /vLLM chia đều các head/.test(errorText(e.message)));
});

test("view 6 unsupported models are named with a Vietnamese reason", () => {
  const swa = read("data/golden/formula-gemma4-26b-a4b-kv-global-heads-f16-32k.json").input.model;
  const d: UiData = { ...data, models: [...data.models, { id: "swa", status: "verified", attention: swa.attention,
    fields: Object.fromEntries(Object.entries({ ...swa, params_total: 1 }).map(([k, v]) => [k, { value: v, method: "test", status: "verified" }])) }] };
  assert.deepEqual(vllmSupport(d).map((x) => x.error), [null, "vLLM cấp phát hybrid chưa được mô hình hoá cho model này (có layer sliding-window hoặc linear attention)"]);
  assert.match(errorText("vLLM KV cache dtype must be one of f16, bf16, fp8"), /không dùng được với vLLM/);
  assert.equal(fmtCount({ low: 6, typical: 6, high: 6 }), "6");
});

test("view 6 hybrid: Olmo-3.1-32B-Think (sliding + full) on H100 sums blocks over vLLM KV cache groups", () => {
  const og = read("data/golden/formula-vllm-olmo31-32b-sliding-users-queued-h100.json");
  const om = read("data/models/allenai--olmo-3.1-32b-think.json");
  const d: UiData = { ...data, models: [{ id: om.id, status: om.status, attention: om.architecture.attention, fields: om.fields }] };
  const i = og.input;
  const c: ServeConfig = { ...cfg, model: om.id, kv: i.kv_dtype, block: i.block_size, users: i.users, prompt: i.prompt_tokens, output: i.output_tokens };
  const os = buildServe(serveInput(d, c));
  assert.equal(os.r.usersServed.typical, og.expected.value);
  assert.equal(os.r.blocksPerUser, 352); // 157 full + 3 sliding groups x 65
  const f = serveDetails(d, c, os, "GB").served.formula;
  assert.match(f, /tổng qua 4 nhóm KV của vLLM = nhóm 1 full \(16 layer\): 157 \+ nhóm 2 sliding \(16 layer\): 65/);
  assert.match(errorText("vLLM Gated DeltaNet state needs torch_dtype (and mamba_ssm_dtype when config.json sets it)"), /thiếu torch_dtype/);
});

test("view 6 weight precision: FP8 checkpoint weights are half of BF16", () => {
  const bf16 = buildServe(serveInput(data, cfg)).r.weights.typical;
  const fp8 = buildServe(serveInput(data, { ...cfg, wdtype: "fp8" })).r.weights.typical;
  assert.equal(fp8 * 2, bf16);
});
