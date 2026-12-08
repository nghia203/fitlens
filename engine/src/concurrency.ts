// "How many users can it serve?" — vLLM paged KV pool (view 6). Pure, no I/O.
// Follows vLLM e9316b5bd79b270d6fda660a633f4882523effe7 (sources in data/golden/formula-vllm-*.json):
//   requested   = ceil(total_memory * gpu_memory_utilization)                       v1/worker/utils.py request_memory
//   pool        = requested - non_kv_cache_memory - cudagraph_memory_estimate         v1/worker/gpu_worker.py
//   all-full-attention model -> one KV cache group of every layer                     v1/core/kv_cache_planning.py
//   bytes/block = sum over layers of block_size * kv_heads * (head + head_v) * dtype   v1/kv_cache_interface.py
//   num_blocks  = pool // bytes_per_block, one of them is the null block                v1/core/block_pool.py
//   blocks/request = cdiv(tokens, block_size)                                          single_type_kv_cache_manager.py
// Not modelled (listed in result.notModelled): activation peak, non-torch memory (CUDA context, NCCL),
// CUDA graph memory, prefix-cache sharing, preemption/chunked-prefill dynamics, speculative decoding, TP > 1.
import {
  activeParams, asRange, checkRelErr, decodeUpperBoundTps, EngineError, errFor, kvCacheBytes, layerMemory, weightsBytes,
  type KvDtype, type ModelShape, type Range, type RelErr,
} from "./memory.ts";

// vllm/config/cache.py CacheConfig.DEFAULT_BLOCK_SIZE; kept unless the attention backend rejects 64 (FlashAttention, FlashMLA accept it).
export const VLLM_DEFAULT_BLOCK_SIZE = 64;

export interface ConcurrencyInput {
  model: ModelShape;
  weightBpw: number;
  includeMtp?: boolean; // vLLM loads the MTP head only for speculative decoding (default false)
  kvDtype: KvDtype; // vLLM: f16 | bf16 | fp8
  memoryGb: number; // one GPU, vendor GB (1e9 bytes)
  gpuMemoryUtilization: number; // data/runtimes/vllm.json gpu_memory_utilization_default*
  blockSize?: number; // --block-size, default VLLM_DEFAULT_BLOCK_SIZE
  users: number;
  promptTokens: number; // mean
  outputTokens: number; // mean
  bandwidthGBs?: number;
  relErr: RelErr;
}

export interface UserBlocks {
  user: number; // 0-based
  firstBlock: number; // index among usable blocks (null block excluded)
  blocks: number;
}

export type NotModelled =
  | "activation_peak" | "non_torch_memory" | "cuda_graph_memory" | "prefix_cache_sharing"
  | "preemption_dynamics" | "speculative_decoding" | "tensor_parallel" | "moe_experts_touched_grow_with_batch";

export interface ConcurrencyResult {
  requestedBytes: number; // ceil(memory * utilization)
  weights: Range;
  kvPool: Range; // requested - weights; can be negative (model does not fit)
  bytesPerBlock: Range;
  totalBlocks: Range; // usable blocks (null block excluded), >= 0
  blockSize: number;
  tokensPerUser: number; // prompt + output: slots held at the end of a request
  blocksPerUser: number; // exact count, cdiv(tokensPerUser, blockSize)
  usersServed: Range;
  usersQueued: Range;
  poolFull: boolean; // typical: some users wait
  allocation: UserBlocks[]; // typical, served users only, contiguous for drawing
  kvReadPerUser: Range; // KV bytes one served user's decode step reads (end of request)
  // Bandwidth roofline (no efficiency factor) with usersServed running at once; null without bandwidth.
  // With 0 served it is the 1-user value.
  perUserTps: Range | null;
  aggregateTps: Range | null;
  notModelled: NotModelled[];
}

const VLLM_KV_DTYPES: KvDtype[] = ["f16", "bf16", "fp8"];

// vLLM loads the whole checkpoint (vision tower included) except speculative-decoding layers
// (deepseek_v2.py load_weights: "skip spec decode layers for main model").
function vllmWeightParams(m: ModelShape, includeMtp: boolean): number {
  if (m.params_total == null) throw new EngineError("params_total is required");
  if (includeMtp) return m.params_total;
  return m.params_total - (m.params_mtp ?? 0);
}

// Only models whose every layer is full attention with its own cache: vLLM puts them in one KV cache group.
// Sliding window (own block size, admission cap from max_num_batched_tokens), linear attention (mamba
// block size alignment), DSA indexer (second page size) and KV-shared layers go through the hybrid
// allocator, which is not modelled; refuse instead of guessing.
function checkSupported(m: ModelShape, kvDtype: KvDtype): void {
  if (!VLLM_KV_DTYPES.includes(kvDtype)) throw new EngineError(`vLLM KV cache dtype must be one of ${VLLM_KV_DTYPES.join(", ")}`);
  if (m.attention === "mla" && kvDtype === "fp8") throw new EngineError("vLLM fp8 MLA cache (fp8_ds_mla) layout is not modelled");
  if (m.index_head_dim != null) throw new EngineError("DSA indexer cache: vLLM hybrid KV cache groups not modelled");
  if ((m.num_kv_shared_layers ?? 0) > 0) throw new EngineError("KV-shared layers: vLLM hybrid KV cache groups not modelled");
  const kinds = new Set(layerMemory(m, 1, 1, kvDtype).map((l) => l.kind));
  if (kinds.has("sliding") || kinds.has("linear")) {
    throw new EngineError("sliding-window / linear-attention layers: vLLM hybrid KV cache allocator not modelled");
  }
  // Profile has Gated DeltaNet sizes but no layer_types (e.g. qwen3_next): every layer would wrongly count as full attention.
  if (m.linear_conv_kernel_dim != null) throw new EngineError("linear_* sizes without linear_attention layer_types: profile incomplete");
}

const blocksIn = (pool: number, perBlock: number) => Math.max(0, Math.floor(pool / perBlock) - 1);

export function simulateConcurrency(i: ConcurrencyInput): ConcurrencyResult {
  checkRelErr(i.relErr);
  checkSupported(i.model, i.kvDtype);
  if (!(i.memoryGb > 0)) throw new EngineError("memory_gb must be positive");
  if (!(i.gpuMemoryUtilization > 0 && i.gpuMemoryUtilization <= 1)) throw new EngineError("gpu_memory_utilization must be in (0, 1]");
  const blockSize = i.blockSize ?? VLLM_DEFAULT_BLOCK_SIZE;
  if (!Number.isInteger(blockSize) || blockSize < 1) throw new EngineError("block_size must be a positive integer");
  for (const [k, v] of [["users", i.users], ["prompt_tokens", i.promptTokens], ["output_tokens", i.outputTokens]] as const) {
    if (!Number.isInteger(v) || v < 0) throw new EngineError(`${k} must be a non-negative integer`);
  }
  const tokensPerUser = i.promptTokens + i.outputTokens;
  if (tokensPerUser < 1) throw new EngineError("prompt_tokens + output_tokens must be >= 1");

  const requestedBytes = Math.ceil(i.memoryGb * 1e9 * i.gpuMemoryUtilization);
  const weights = asRange(weightsBytes(vllmWeightParams(i.model, i.includeMtp ?? false), i.weightBpw), errFor(i.relErr, "weights"));
  const kvPool = { low: requestedBytes - weights.high, typical: requestedBytes - weights.typical, high: requestedBytes - weights.low };
  const kvErr = errFor(i.relErr, "kv");
  // One group of all layers: a block's bytes equal the KV of blockSize tokens across the model.
  const bytesPerBlock = asRange(kvCacheBytes(i.model, blockSize, 1, i.kvDtype), kvErr);
  const totalBlocks = {
    low: blocksIn(kvPool.low, bytesPerBlock.high),
    typical: blocksIn(kvPool.typical, bytesPerBlock.typical),
    high: blocksIn(kvPool.high, bytesPerBlock.low),
  };
  const blocksPerUser = Math.ceil(tokensPerUser / blockSize);
  const served = (blocks: number) => Math.min(i.users, Math.floor(blocks / blocksPerUser));
  const usersServed = { low: served(totalBlocks.low), typical: served(totalBlocks.typical), high: served(totalBlocks.high) };
  const usersQueued = { low: i.users - usersServed.high, typical: i.users - usersServed.typical, high: i.users - usersServed.low };
  const allocation = Array.from({ length: usersServed.typical }, (_, user) => ({ user, firstBlock: user * blocksPerUser, blocks: blocksPerUser }));

  const kvReadPerUser = asRange(kvCacheBytes(i.model, tokensPerUser, 1, i.kvDtype), kvErr);
  let perUserTps: Range | null = null;
  let aggregateTps: Range | null = null;
  const notModelled: NotModelled[] = [
    "activation_peak", "non_torch_memory", "cuda_graph_memory", "prefix_cache_sharing", "preemption_dynamics", "speculative_decoding", "tensor_parallel",
  ];
  if (i.bandwidthGBs != null) {
    const active = asRange(weightsBytes(activeParams(i.model), i.weightBpw), errFor(i.relErr, "weights"));
    // shortcut: MoE reads params_active per step; a batch touches more experts (up to params_total), so tok/s is optimistic for large batches. Upgrade with a sourced expert-coverage model.
    if ((i.model.num_experts ?? 1) > 1) notModelled.push("moe_experts_touched_grow_with_batch");
    const tps = (w: number, n: number, kv: number) => decodeUpperBoundTps(w, Math.max(1, n) * kv, i.bandwidthGBs!);
    perUserTps = {
      low: tps(active.high, usersServed.high, kvReadPerUser.high),
      typical: tps(active.typical, usersServed.typical, kvReadPerUser.typical),
      high: tps(active.low, usersServed.low, kvReadPerUser.low),
    };
    const agg = (w: number, n: number, kv: number) => n * tps(w, n, kv);
    aggregateTps = {
      low: agg(active.high, usersServed.low, kvReadPerUser.high),
      typical: agg(active.typical, usersServed.typical, kvReadPerUser.typical),
      high: agg(active.low, usersServed.high, kvReadPerUser.low),
    };
  }
  return {
    requestedBytes, weights, kvPool, bytesPerBlock, totalBlocks, blockSize, tokensPerUser, blocksPerUser,
    usersServed, usersQueued, poolFull: usersQueued.typical > 0, allocation, kvReadPerUser, perUserTps, aggregateTps, notModelled,
  };
}
