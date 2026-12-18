// "How many users can it serve?" — vLLM paged KV pool (view 6). Pure, no I/O.
// Follows vLLM e9316b5bd79b270d6fda660a633f4882523effe7 (sources in data/golden/formula-vllm-*.json):
//   requested   = ceil(total_memory * gpu_memory_utilization)                       v1/worker/utils.py request_memory
//                 total_memory is what torch reads: the vendor's "80 GB" is GiB (memory_gb * 2^30; nvidia-smi 81559 MiB)
//   pool        = requested - non_kv_cache_memory - cudagraph_memory_estimate         v1/worker/gpu_worker.py
//   groups      = layers bucketed by manager (full / sliding window / mamba), each bucket split into
//                 groups of group_size layers (min bucket, or max if max < 1.5 min)    v1/core/kv_cache_planning.py
//   bytes/block = largest group's layers * page; all groups draw block ids from one pool
//   num_blocks  = pool // bytes_per_block, one of them is the null block                v1/core/block_pool.py
//   blocks/request = sum over groups (full: cdiv(tokens, bs); sliding: minus blocks behind the window;
//                    mamba: current state + held resume state)                         single_type_kv_cache_manager.py
//   Gated DeltaNet models raise block_size until the attention page holds the state   platforms/interface.py
//   tensor parallel = each GPU is a worker with its own pool: 1/tp of the weights, max(1, kv_heads // tp) KV heads
//                 (the MLA latent is not split), 1/tp of the Gated DeltaNet state; blocks = the smallest rank's  config/model.py, kv_cache_planning.py
// Not modelled (listed in result.notModelled): activation peak, non-torch memory (CUDA context, NCCL),
// CUDA graph memory, prefix-cache sharing, preemption/chunked-prefill dynamics, speculative decoding; with TP > 1 the
// weights every GPU keeps whole and the all-reduce time.
import {
  activeParams, asRange, checkRelErr, decodeUpperBoundTps, EngineError, errFor, KV_BYTES, kvElemsPerTokenPerLayer, layerMemory, weightsBytes,
  type KvDtype, type ModelShape, type Range, type RelErr,
} from "./memory.ts";

// vllm/config/cache.py CacheConfig.DEFAULT_BLOCK_SIZE; kept unless the attention backend rejects 64 (FlashAttention, FlashMLA accept it).
export const VLLM_DEFAULT_BLOCK_SIZE = 64;

export interface ConcurrencyInput {
  model: ModelShape;
  weightBpw: number;
  includeMtp?: boolean; // vLLM loads the MTP head only for speculative decoding (default false)
  kvDtype: KvDtype; // vLLM: f16 | bf16 | fp8
  memoryGb: number; // one GPU, vendor GB, read as GiB (2^30 bytes) as the runtime measures it
  tensorParallel?: number; // --tensor-parallel-size: identical GPUs, default 1
  gpuMemoryUtilization: number; // data/runtimes/vllm.json gpu_memory_utilization_default*
  blockSize?: number; // --block-size, default VLLM_DEFAULT_BLOCK_SIZE; raised for Gated DeltaNet models (result.blockSize)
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

export interface KvGroup {
  kind: "full" | "sliding" | "linear"; // linear = Gated DeltaNet state (vLLM MambaManager)
  layers: number;
  blockSize: number; // tokens per block (a linear group holds one state per block)
  bytesPerBlock: number; // this group's layers * page; the pool block is the largest group's
  blocksPerUser: number; // held at the end of a request
}

export type NotModelled =
  | "activation_peak" | "non_torch_memory" | "cuda_graph_memory" | "prefix_cache_sharing"
  | "preemption_dynamics" | "speculative_decoding" | "tp_replicated_weights" | "tp_communication" | "moe_experts_touched_grow_with_batch";

// Memory figures are per GPU; blocks, users and tok/s are the whole server's (a block id spans every GPU).
export interface ConcurrencyResult {
  requestedBytes: number; // ceil(memory * utilization)
  weights: Range;
  kvPool: Range; // requested - weights; can be negative (model does not fit)
  bytesPerBlock: Range;
  totalBlocks: Range; // usable blocks (null block excluded), >= 0
  blockSize: number;
  tokensPerUser: number; // prompt + output: slots held at the end of a request
  blocksPerUser: number; // pool blocks one user holds at the end of a request, summed over groups
  groups: KvGroup[]; // vLLM KV cache groups; one full group (blocksPerUser = cdiv(tokens, blockSize)) for full-attention models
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

const DTYPE_BYTES: Record<string, number> = { bfloat16: 2, float16: 2, float32: 4 };
// v1/attention/backends/flash_attn.py get_supported_kernel_block_sizes: [MultipleOf(16)].
const FA_KERNEL_BLOCK = 16;
// GDN prefix-cache checkpoint alignment on CUDA: FLA_CHUNK_SIZE = FLASHINFER_GDN_CHECKPOINT_ALIGNMENT = 64.
const GDN_CHECKPOINT_ALIGNMENT = 64;

// One GPU's share of the heads under tensor parallel, as vLLM shards them (models/qwen3.py, config/model.py
// get_num_kv_heads, mamba_utils.py gated_delta_net_state_shape); the cache layout below then runs unchanged on it.
function rankShape(m: ModelShape, tp: number): ModelShape {
  if (tp === 1) return m;
  const split = (name: string, n: number | null | undefined, replicate: boolean) => {
    if (n == null) return n;
    if (replicate && n < tp ? tp % n : n % tp) throw new EngineError(`tensor_parallel_size ${tp} does not divide ${name} ${n}`);
    return Math.max(1, Math.floor(n / tp));
  };
  if (m.num_attention_heads == null) throw new EngineError("tensor parallel needs num_attention_heads");
  return {
    ...m,
    num_attention_heads: split("num_attention_heads", m.num_attention_heads, false)!,
    // Fewer KV heads than GPUs: each GPU keeps a copy of one (tp must be a multiple of the head count).
    num_key_value_heads: split("num_key_value_heads", m.num_key_value_heads, true) ?? undefined,
    num_global_key_value_heads: split("num_global_key_value_heads", m.num_global_key_value_heads, true),
    linear_num_key_heads: split("linear_num_key_heads", m.linear_num_key_heads, false) ?? undefined,
    linear_num_value_heads: split("linear_num_value_heads", m.linear_num_value_heads, false) ?? undefined,
  };
}

const cdiv = (a: number, b: number) => Math.ceil(a / b);
const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
const lcm = (a: number, b: number) => (a / gcd(a, b)) * b;

interface Plan { blockSize: number; page: number; groups: { kind: KvGroup["kind"]; layers: number }[]; perToken: Record<"full" | "sliding", number>; state: number }

// vLLM Gated DeltaNet state of one layer, tp 1, no speculative tokens (mamba_utils.py gated_delta_net_state_shape):
// conv (Dk*Hk*2 + Dv*Hv) x (K - 1) in the model dtype, ssm Hv x Dv x Dk in mamba_ssm_dtype (else the model dtype).
// shortcut: a profile without mamba_ssm_dtype is read as a config.json without it; Qwen3.5 sets it, so its profiles need the field.
function gdnStateBytes(m: ModelShape): number {
  const { linear_conv_kernel_dim: k, linear_num_key_heads: hk, linear_key_head_dim: dk, linear_num_value_heads: hv, linear_value_head_dim: dv } = m;
  if (k == null || hk == null || dk == null || hv == null || dv == null) throw new EngineError("linear_attention layers need the Gated DeltaNet sizes");
  const conv = m.torch_dtype == null ? undefined : DTYPE_BYTES[m.torch_dtype];
  const ssm = DTYPE_BYTES[m.mamba_ssm_dtype ?? m.torch_dtype ?? ""];
  if (conv == null || ssm == null) throw new EngineError("vLLM Gated DeltaNet state needs torch_dtype (and mamba_ssm_dtype when config.json sets it)");
  return (dk * hk * 2 + dv * hv) * (k - 1) * conv + hv * dv * dk * ssm;
}

// vLLM KV cache groups for one GPU (uniform page size path). Refuses layouts that need page padding or packing
// (Gemma 4 mixed head sizes), KV-shared layers, the DSA indexer and fp8 MLA instead of guessing.
function planGroups(m: ModelShape, kvDtype: KvDtype, requestedBlockSize: number): Plan {
  if (!VLLM_KV_DTYPES.includes(kvDtype)) throw new EngineError(`vLLM KV cache dtype must be one of ${VLLM_KV_DTYPES.join(", ")}`);
  if (m.attention === "mla" && kvDtype === "fp8") throw new EngineError("vLLM fp8 MLA cache (fp8_ds_mla) layout is not modelled");
  if (m.attention === "compressed") throw new EngineError("DeepSeek-V4 compressed attention (compress_ratios): vLLM KV cache layout not modelled");
  if (m.index_head_dim != null) throw new EngineError("DSA indexer cache: vLLM hybrid KV cache groups not modelled");
  if ((m.num_kv_shared_layers ?? 0) > 0) throw new EngineError("KV-shared layers: vLLM hybrid KV cache groups not modelled");
  if (m.layer_types?.some((t) => t === "mamba" || t === "moe" || t === "mlp")) throw new EngineError("Mamba2 hybrid (nemotron_h): vLLM cache layout not modelled");
  const kinds = layerMemory(m, 1, 1, kvDtype).map((l) => l.kind);
  const count = (k: KvGroup["kind"]) => kinds.filter((x) => x === k).length;
  // Profile has Gated DeltaNet sizes but no layer_types (e.g. qwen3_next): every layer would wrongly count as full attention.
  if (m.linear_conv_kernel_dim != null && count("linear") === 0) throw new EngineError("linear_* sizes without linear_attention layer_types: profile incomplete");
  const perToken = {
    full: count("full") ? kvElemsPerTokenPerLayer(m, true) * KV_BYTES[kvDtype] : 0,
    sliding: count("sliding") ? kvElemsPerTokenPerLayer(m, false) * KV_BYTES[kvDtype] : 0,
  };
  if (perToken.full && perToken.sliding && perToken.full !== perToken.sliding) {
    throw new EngineError("full and sliding-window layers with different KV sizes: vLLM page padding / packed layout not modelled");
  }
  const attn1 = perToken.full || perToken.sliding;
  if (!attn1) throw new EngineError("no attention layer: attention-free vLLM models not modelled");
  if (m.attention === "mla" && kinds.some((k) => k !== "full")) throw new EngineError("MLA with sliding-window / linear-attention layers not modelled");
  let blockSize = requestedBlockSize;
  let state = 0;
  if (count("sliding")) {
    if (m.sliding_window == null) throw new EngineError("sliding-window layers need sliding_window in the profile");
    if (count("linear")) throw new EngineError("sliding-window + linear-attention layers in one model not modelled");
    // attention.py: a sliding layer takes the primary block size when FlashAttention can run it unsplit.
    if (blockSize % FA_KERNEL_BLOCK !== 0) throw new EngineError(`sliding-window layers with a block size not a multiple of ${FA_KERNEL_BLOCK} not modelled`);
  }
  if (count("linear")) {
    state = gdnStateBytes(m);
    // platforms/interface.py _align_hybrid_block_size, prefix caching on (default), FlashAttention, CUDA.
    const align = lcm(Math.max(FA_KERNEL_BLOCK, blockSize), GDN_CHECKPOINT_ALIGNMENT);
    const attnBlock = FA_KERNEL_BLOCK * cdiv(align * cdiv(state, align * attn1), FA_KERNEL_BLOCK);
    blockSize = Math.max(blockSize, attnBlock);
  }
  // Mamba pages are padded up to the attention page, so every group shares page = blockSize * attn1.
  const buckets = (["full", "sliding", "linear"] as const).map((kind) => ({ kind, n: count(kind) })).filter((b) => b.n > 0);
  const lo = Math.min(...buckets.map((b) => b.n));
  const hi = Math.max(...buckets.map((b) => b.n));
  const groupSize = hi < lo * 1.5 ? hi : lo;
  const groups = buckets.flatMap(({ kind, n }) => {
    const g = cdiv(n, groupSize);
    return Array.from({ length: g }, (_, i) => ({ kind, layers: Math.floor(n / g) + (i < n % g ? 1 : 0) }));
  });
  return { blockSize, page: blockSize * attn1, groups, perToken, state };
}

// Blocks one request holds after its last decode step (tokens = prompt + output already in the cache).
function heldBlocks(kind: KvGroup["kind"], tokens: number, prompt: number, blockSize: number, window: number): number {
  const all = cdiv(tokens, blockSize);
  // SlidingWindowManager frees blocks wholly before the last (window - 1) computed tokens.
  if (kind === "sliding") return all - Math.floor(Math.max(0, tokens - window) / blockSize);
  // MambaManager with prefix caching: the running state, plus the state at the last block boundary
  // past the prompt (_decode_resume_block_idx) once decode has crossed one.
  if (kind === "linear") return 1 + (all - 2 >= Math.floor(prompt / blockSize) ? 1 : 0);
  return all;
}

const blocksIn = (pool: number, perBlock: number) => Math.max(0, Math.floor(pool / perBlock) - 1);

export function simulateConcurrency(i: ConcurrencyInput): ConcurrencyResult {
  checkRelErr(i.relErr);
  if (!(i.memoryGb > 0)) throw new EngineError("memory_gb must be positive");
  if (!(i.gpuMemoryUtilization > 0 && i.gpuMemoryUtilization <= 1)) throw new EngineError("gpu_memory_utilization must be in (0, 1]");
  const requestedBlockSize = i.blockSize ?? VLLM_DEFAULT_BLOCK_SIZE;
  if (!Number.isInteger(requestedBlockSize) || requestedBlockSize < 1) throw new EngineError("block_size must be a positive integer");
  const tp = i.tensorParallel ?? 1;
  if (!Number.isInteger(tp) || tp < 1) throw new EngineError("tensor_parallel_size must be a positive integer");
  const rank = rankShape(i.model, tp);
  const plan = planGroups(rank, i.kvDtype, requestedBlockSize);
  const blockSize = plan.blockSize;
  for (const [k, v] of [["users", i.users], ["prompt_tokens", i.promptTokens], ["output_tokens", i.outputTokens]] as const) {
    if (!Number.isInteger(v) || v < 0) throw new EngineError(`${k} must be a non-negative integer`);
  }
  const tokensPerUser = i.promptTokens + i.outputTokens;
  if (tokensPerUser < 1) throw new EngineError("prompt_tokens + output_tokens must be >= 1");

  // shortcut: memory_gb * 2^30 is a little above what the driver reports (H100 +361 MiB); upgrade with a sourced per-card total.
  const requestedBytes = Math.ceil(i.memoryGb * 2 ** 30 * i.gpuMemoryUtilization);
  // shortcut: every weight split by tp; norms, MoE routers and KV projections copied to each GPU (fewer KV heads than GPUs)
  // stay whole, a small share of the model. Upgrade with per-tensor sizes from the checkpoint index.
  const weights = asRange(weightsBytes(vllmWeightParams(i.model, i.includeMtp ?? false), i.weightBpw) / tp, errFor(i.relErr, "weights"));
  const kvPool = { low: requestedBytes - weights.high, typical: requestedBytes - weights.typical, high: requestedBytes - weights.low };
  const kvErr = errFor(i.relErr, "kv");
  const bytesPerBlock = asRange(Math.max(...plan.groups.map((g) => g.layers)) * plan.page, kvErr);
  const totalBlocks = {
    low: blocksIn(kvPool.low, bytesPerBlock.high),
    typical: blocksIn(kvPool.typical, bytesPerBlock.typical),
    high: blocksIn(kvPool.high, bytesPerBlock.low),
  };
  const window = i.model.sliding_window ?? Infinity;
  const groups: KvGroup[] = plan.groups.map((g) => ({
    ...g, blockSize, bytesPerBlock: g.layers * plan.page, blocksPerUser: heldBlocks(g.kind, tokensPerUser, i.promptTokens, blockSize, window),
  }));
  const blocksPerUser = groups.reduce((s, g) => s + g.blocksPerUser, 0);
  const served = (blocks: number) => Math.min(i.users, Math.floor(blocks / blocksPerUser));
  const usersServed = { low: served(totalBlocks.low), typical: served(totalBlocks.typical), high: served(totalBlocks.high) };
  const usersQueued = { low: i.users - usersServed.high, typical: i.users - usersServed.typical, high: i.users - usersServed.low };
  const allocation = Array.from({ length: usersServed.typical }, (_, user) => ({ user, firstBlock: user * blocksPerUser, blocks: blocksPerUser }));

  // A decode step reads every cached token of full layers, the window of sliding layers and each linear layer's state.
  const kvRead = groups.reduce((s, g) => s + g.layers * (g.kind === "linear" ? plan.state
    : plan.perToken[g.kind] * Math.min(tokensPerUser, g.kind === "sliding" ? window : Infinity)), 0);
  const kvReadPerUser = asRange(kvRead, kvErr);
  let perUserTps: Range | null = null;
  let aggregateTps: Range | null = null;
  const notModelled: NotModelled[] = [
    "activation_peak", "non_torch_memory", "cuda_graph_memory", "prefix_cache_sharing", "preemption_dynamics", "speculative_decoding",
    ...(tp > 1 ? ["tp_replicated_weights", "tp_communication"] as const : []),
  ];
  if (i.bandwidthGBs != null) {
    // The GPUs read their own shard at the same time: one step reads 1/tp of the weights and the rank's KV on each.
    const active = asRange(weightsBytes(activeParams(i.model), i.weightBpw) / tp, errFor(i.relErr, "weights"));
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
    requestedBytes, weights, kvPool, bytesPerBlock, totalBlocks, blockSize, tokensPerUser, blocksPerUser, groups,
    usersServed, usersQueued, poolFull: usersQueued.typical > 0, allocation, kvReadPerUser, perUserTps, aggregateTps, notModelled,
  };
}
