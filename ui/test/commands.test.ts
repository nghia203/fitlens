// Run commands: every flag follows the config the estimate was made for (llama-server README, llama-context.cpp n_ctx_seq, Ollama FAQ, vLLM args).
import { test } from "node:test";
import assert from "node:assert/strict";
import { llamaServer, ollama, vllmServe, type RunConfig } from "../src/commands.ts";

const base: RunConfig = { file: "Qwen3.6-27B-Q4_K_M.gguf", layers: 64, kv: "f16", ctx: 32768, seq: 1 };

test("llama-server: one slot, every layer and the output on the GPU, defaults left out", () => {
  assert.equal(llamaServer(base).text, "llama-server -m Qwen3.6-27B-Q4_K_M.gguf -c 32768 -ngl 65");
});

test("llama-server: -c covers every slot, KV types use llama.cpp names, options map one to one", () => {
  const c = llamaServer({ ...base, seq: 4, kv: "fp8", ub: 2048, swa: true, nku: true });
  assert.equal(c.text, "llama-server -m Qwen3.6-27B-Q4_K_M.gguf -c 131072 -ngl 65 -np 4 -ub 2048 -ctk f8_e4m3 -ctv f8_e4m3 --swa-full --no-kv-unified");
  assert.ok(llamaServer({ ...base, kv: "q8_0" }).notes.some((n) => n.includes("-fa")));
  // b13413 types beyond q8_0 / q4_0, and what a default CUDA build does with them.
  const q51 = llamaServer({ ...base, kv: "q5_1" });
  assert.ok(q51.text.endsWith("-ctk q5_1 -ctv q5_1") && q51.notes.some((n) => n.includes("GGML_CUDA_FA_QUANTS=all")));
  assert.ok(llamaServer({ ...base, kv: "iq4_nl" }).notes.some((n) => n.includes("q4_0")));
  assert.ok(!llamaServer({ ...base, kv: "q4_0" }).notes.some((n) => n.includes("CUDA")));
  assert.equal(llamaServer({ ...base, ngl: 20, ts: [3, 1] }).text, "llama-server -m Qwen3.6-27B-Q4_K_M.gguf -c 32768 -ngl 20 -ts 3,1");
  assert.ok(llamaServer({ ...base, file: "my model.gguf" }).text.includes("-m 'my model.gguf'"));
});

test("ollama: per-request context, parallel requests, quantized KV with flash attention; unsupported options are named", () => {
  const c = ollama({ ...base, seq: 2, kv: "q8_0", local: false, quant: "Q4_K_M" });
  assert.equal(c.text.split("\n")[0], "OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve");
  assert.equal(c.text.split("\n")[1], "ollama run hf.co/<repo-GGUF>:Q4_K_M");
  assert.ok(ollama({ ...base, kv: "fp8", local: false, quant: "Q4_K_M" }).notes.some((n) => n.includes("fp8")));
  assert.ok(ollama({ ...base, swa: true, local: false, quant: "Q4_K_M" }).notes.some((n) => n.includes("--swa-full")));
  const l = ollama({ ...base, file: "Llama-3.1-8B-Q4_K_M-00001-of-00002.gguf", local: true, quant: "GGUF" });
  assert.ok(l.text.includes("FROM ./Llama-3.1-8B-Q4_K_M-00001-of-00002.gguf") && l.text.includes("ollama create llama-3.1-8b-q4_k_m -f Modelfile"));
});

test("vllm: the repo id, max length, users; defaults left out", () => {
  assert.equal(vllmServe({ model: "Qwen/Qwen3.6-27B", ctx: 5000, users: 32, kv: "auto", util: null, block: 16, defaultBlock: 16 }).text,
    "vllm serve Qwen/Qwen3.6-27B --max-model-len 5000 --max-num-seqs 32");
  assert.equal(vllmServe({ model: "Qwen/Qwen3.6-27B", ctx: 5000, users: 8, kv: "fp8", util: 0.85, block: 32, defaultBlock: 16 }).text,
    "vllm serve Qwen/Qwen3.6-27B --max-model-len 5000 --max-num-seqs 8 --kv-cache-dtype fp8 --gpu-memory-utilization 0.85 --block-size 32");
  assert.equal(vllmServe({ model: "Qwen/Qwen3.6-27B", ctx: 5000, users: 8, kv: "auto", util: null, block: 16, defaultBlock: 16, tp: 2 }).text,
    "vllm serve Qwen/Qwen3.6-27B --max-model-len 5000 --max-num-seqs 8 --tensor-parallel-size 2");
});
