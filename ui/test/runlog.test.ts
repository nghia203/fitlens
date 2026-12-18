// Pasted runtime logs: lines in the format of the pinned llama.cpp / vLLM sources, the settings they ran with, and the comparison.
import { test } from "node:test";
import assert from "node:assert/strict";
import { compareLlama, ftypeQuant, logConfig, mismatches, parseLog, sameName, sameShape, shapeMatches, verdict, type LlamaLog, type VllmLog } from "../src/runlog.ts";
import type { FitResult } from "../../engine/src/fit.ts";

const MiB = 1024 ** 2;
// Shape of a llama-server start on one CUDA GPU (printf formats from llama-model.cpp, llama-kv-cache.cpp, llama-context.cpp).
const LLAMA = `
print_info: file type   = Q4_K - Medium
print_info: file size   = 4.58 GiB (4.89 BPW)
load_tensors: offloading 32 repeating layers to GPU
load_tensors: offloaded 33/33 layers to GPU
load_tensors:        CUDA0 model buffer size =  4403.49 MiB
load_tensors:   CPU_Mapped model buffer size =   281.81 MiB
llama_context: n_seq_max             = 2
llama_context: n_ctx                 = 16384
llama_context: n_ctx_seq             = 16384
llama_context: n_batch               = 2048
llama_context: n_ubatch              = 512
llama_context: kv_unified            = true
llama_context: n_ctx_seq (16384) < n_ctx_train (131072) -- the full capacity of the model will not be utilized
llama_context:  CUDA_Host  output buffer size =     0.98 MiB
llama_kv_cache:      CUDA0 KV buffer size =  2048.00 MiB
llama_kv_cache: size = 2048.00 MiB ( 16384 cells,  32 layers,  2/1 seqs), K (f16): 1024.00 MiB, V (f16): 1024.00 MiB
llama_context:      CUDA0 compute buffer size =   560.00 MiB
llama_context:  CUDA_Host compute buffer size =    40.01 MiB
`;

const R = (x: number, e = 0.05) => ({ low: x * (1 - e), typical: x, high: x * (1 + e) });
const fit = (w: number, kv: number): FitResult => ({ capacityBytes: 24e9, weights: R(w), gpuWeightsExact: true, cpuWeights: R(281.81 * MiB), kv: R(kv), recurrent: null,
  used: R(w + kv), free: R(24e9 - w - kv), verdict: "fits" });

test("llama.cpp: buffers per device, KV line, context settings and file type", () => {
  const l = parseLog(LLAMA) as LlamaLog;
  assert.equal(l.runtime, "llama.cpp");
  assert.equal(l.model.CUDA0, 4403.49 * MiB);
  assert.equal(l.model.CPU_Mapped, 281.81 * MiB);
  assert.equal(l.compute.CUDA0, 560 * MiB);
  assert.deepEqual(l.kvLines, [{ bytes: 2048 * MiB, cells: 16384, layers: 32, seqs: 2, k: "f16", v: "f16" }]);
  assert.deepEqual([l.nSeq, l.nCtx, l.nCtxSeq, l.nUbatch, l.kvUnified], [2, 16384, 16384, 512, true]);
  assert.deepEqual(l.offloaded, [33, 33]);
  assert.equal(l.fileBpw, 4.89);
  assert.equal(ftypeQuant(l.fileType), "Q4_K_M");
});

test("llama.cpp: the settings of the run, and what differs from the screen", () => {
  const l = parseLog(LLAMA) as LlamaLog;
  assert.deepEqual(logConfig(l, ["Q4_K_M", "Q8_0"]), { seq: 2, ctx: 16384, kv: "f16", ub: 512, nku: false, quant: "Q4_K_M" });
  // The b13413 cache types read back as the engine's names.
  const q51 = parseLog("llama_kv_cache: size = 1536.00 MiB ( 32768 cells,  64 layers,  1/1 seqs), K (q5_1):  768.00 MiB, V (q5_1):  768.00 MiB") as LlamaLog;
  assert.equal(logConfig(q51, []).kv, "q5_1");
  assert.deepEqual(mismatches(l, { ctx: 16384, seq: 2, kv: "f16", ub: 512, nku: false, quant: "Q4_K_M" }, ["Q4_K_M"]), []);
  // n_ctx is padded up to 256: 16200 asked → 16384 logged is the same run.
  assert.deepEqual(mismatches(l, { ctx: 16200, seq: 2, kv: "f16", ub: 512, nku: false }, ["Q4_K_M"]), []);
  assert.equal(mismatches(l, { ctx: 8192, seq: 1, kv: "q8_0", ub: 512, nku: false, quant: "Q8_0" }, ["Q4_K_M", "Q8_0"]).length, 4);
  // unified KV with 4 slots: each slot sees all of n_ctx; split KV: n_ctx_seq.
  const split = parseLog("llama_context: n_seq_max = 4\nllama_context: n_ctx = 32768\nllama_context: n_ctx_seq = 8192\nllama_context: kv_unified = false") as LlamaLog;
  assert.deepEqual(logConfig(split, []), { seq: 4, ctx: 8192, nku: true });
});

test("llama.cpp: rows next to the estimate, compute buffer measured only, verdict", () => {
  const l = parseLog(LLAMA) as LlamaLog;
  const rows = compareLlama(l, fit(4403.49 * MiB * 1.02, 2048 * MiB));
  assert.deepEqual(rows.map((x) => x.key), ["weights", "cpuWeights", "kv", "compute", "total"]);
  const w = rows.find((x) => x.key === "weights")!;
  assert.ok(w.inRange && Math.abs(w.err! + 0.0196) < 1e-3);
  assert.equal(rows.find((x) => x.key === "compute")!.predicted, null);
  assert.equal(rows.find((x) => x.key === "compute")!.measured, 560 * MiB); // the CUDA_Host compute buffer is RAM
  assert.equal(verdict(rows)!.tone, "ok");
  const off = compareLlama(l, fit(4403.49 * MiB * 1.4, 2048 * MiB));
  assert.equal(verdict(off)!.tone, "bad");
});

test("llama.cpp: partial offload is not compared against an all-on-GPU estimate", () => {
  const l = parseLog(LLAMA.replace("offloaded 33/33", "offloaded 20/33")) as LlamaLog;
  const rows = compareLlama(l, fit(4403.49 * MiB, 2048 * MiB));
  assert.equal(rows.find((x) => x.key === "weights")!.predicted, null);
  assert.equal(rows.find((x) => x.key === "total"), undefined);
});

test("vLLM: weights, KV pool, tokens and concurrency; first rank wins; unrelated text is null", () => {
  const v = parseLog(`INFO 12-16 10:00:01 [model_runner.py:481] Model loading took 15.26 GiB memory and 12.345678 seconds
(VllmWorker rank=0 pid=1) INFO [gpu_worker.py:906] Available KV cache memory: 52.47 GiB
(VllmWorker rank=1 pid=2) INFO [gpu_worker.py:906] Available KV cache memory: 52.40 GiB
INFO [kv_cache_utils.py:1200] GPU KV cache size: 429,808 tokens, Maximum concurrency for 32,768 tokens per request: 13.12x`) as VllmLog;
  assert.equal(v.runtime, "vllm");
  assert.equal(v.weights, 15.26 * 1024 ** 3);
  assert.equal(v.kvAvail, 52.47 * 1024 ** 3);
  assert.deepEqual([v.kvTokens, v.maxLen, v.concurrency], [429808, 32768, 13.12]);
  assert.equal(parseLog("hello\nworld"), null);
});

test("llama.cpp: the logged model's shape, and the profiles that could be it", () => {
  const l = parseLog(`print_info: arch                  = qwen3
print_info: n_embd                = 4096
print_info: n_layer               = 36
print_info: n_head                = 32
print_info: n_head_kv             = 8
print_info: n_embd_head_k         = 128
print_info: model params          = 8.19 B
print_info: general.name          = Qwen3 8B`) as LlamaLog;
  assert.deepEqual(l.shape, { name: "Qwen3 8B", arch: "qwen3", layers: 36, embd: 4096, heads: 32, kvHeads: 8, headDim: 128, params: 8.19e9 });
  const P = (id: string, layers: number, hidden: number, params: number, status = "verified") => ({ id, status, fields: { num_hidden_layers: { value: layers }, hidden_size: { value: hidden }, num_attention_heads: { value: 32 }, params_total: { value: params } } });
  const ms = [P("a/27b", 64, 5120, 27e9), P("b/Qwen3-8B-FP8", 36, 4096, 8.2e9, "provisional"), P("c/Qwen3-8B", 36, 4096, 8.19e9), P("d/other", 36, 4096, 6e9), P("e/Qwen3Guard-Gen-8B", 36, 4096, 8.19e9)];
  assert.equal(sameShape(l, ms[0]), false);
  assert.equal(sameShape(l, ms[2]), true);
  assert.deepEqual(shapeMatches(l, ms).map((m) => m.id), ["c/Qwen3-8B", "b/Qwen3-8B-FP8", "e/Qwen3Guard-Gen-8B"]);
  assert.equal(sameShape(parseLog("llama_context: n_ctx = 4096") as LlamaLog, ms[0]), null);
  assert.equal(sameShape(l, { id: "x", fields: { ...ms[2].fields, num_key_value_heads: { value: 4 } } }), false);
  assert.ok(sameName(l, "c/Qwen3-8B-FP8") && !sameName(l, "e/Qwen3Guard-Gen-8B"));
});
