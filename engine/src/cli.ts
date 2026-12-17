// Reads a JSON array of {id, input, metric} from stdin and prints {id: value | {error}}.
// Used by tools/accuracy.py to cross-check the TypeScript engine against tools/refmodel.py.
import { simulateConcurrency } from "./concurrency.ts";
import { deviceMemory, deviceWeights, type Device } from "./split.ts";
import { activeParams, decodeTps, kvCacheBytes, layerMemory, mtpKvBytes, recurrentStateBytes, weightParams, weightsBytes, type DecodeFit, type IndexerDtype, type KvDtype, type ModelShape } from "./memory.ts";

interface Job {
  id: string;
  metric: string;
  input: {
    model: ModelShape;
    kv_dtype?: KvDtype;
    indexer_dtype?: IndexerDtype;
    context_tokens?: number;
    sequences?: number;
    n_ubatch?: number;
    swa_full?: boolean;
    kv_unified?: boolean;
    weight_bpw?: number;
    include_mtp?: boolean;
    layer_index?: number;
    n_gpu_layers?: number;
    tensor_split?: number[];
    device?: Device;
    memory_gb?: number;
    gpu_memory_utilization?: number;
    block_size?: number;
    tensor_parallel_size?: number;
    users?: number;
    prompt_tokens?: number;
    output_tokens?: number;
    bandwidth_gbs?: number;
    decode_fit?: DecodeFit;
  };
}

const chunks: Buffer[] = [];
for await (const c of process.stdin) chunks.push(c as Buffer);
const jobs: Job[] = JSON.parse(Buffer.concat(chunks).toString("utf8"));

const out: Record<string, number | { error: string }> = {};
for (const job of jobs) {
  try {
    const i = job.input;
    if (job.metric === "kv_cache_bytes") {
      out[job.id] = kvCacheBytes(i.model, i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch, i.swa_full, i.kv_unified);
    } else if (job.metric === "mtp_kv_cache_bytes") {
      out[job.id] = mtpKvBytes(i.model, i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype);
    } else if (job.metric === "weights_bytes") {
      out[job.id] = weightsBytes(weightParams(i.model, i.include_mtp ?? false), i.weight_bpw ?? NaN);
    } else if (job.metric === "recurrent_state_bytes") {
      out[job.id] = recurrentStateBytes(i.model, i.sequences ?? 1);
    } else if (job.metric === "layer_kv_cache_bytes" || job.metric === "layer_recurrent_state_bytes") {
      const layer = layerMemory(i.model, i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch, i.swa_full, i.kv_unified)[i.layer_index ?? -1];
      if (!layer) throw new Error(`layer_index ${i.layer_index} out of range`);
      const v = job.metric === "layer_kv_cache_bytes" ? layer.kv_cache_bytes : layer.recurrent_state_bytes;
      if (v == null) throw new Error("linear_attention layer needs the Gated DeltaNet sizes");
      out[job.id] = v;
    } else if (job.metric === "device_kv_cache_bytes") {
      const d = deviceMemory(i.model, i.n_gpu_layers ?? NaN, i.tensor_split ?? [], i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch, i.swa_full, i.kv_unified)
        .find((x) => x.device === i.device);
      if (!d) throw new Error(`device ${i.device} not in tensor_split`);
      out[job.id] = d.kv_cache_bytes;
    } else if (job.metric === "device_weights_bytes") {
      const all = deviceWeights(i.model, i.n_gpu_layers ?? NaN, i.tensor_split ?? [], i.weight_bpw ?? NaN);
      if (!all) throw new Error("profile lacks params_per_layer / params_embedding / params_output / tie_word_embeddings");
      const d = all.find((x) => x.device === i.device);
      if (!d) throw new Error(`device ${i.device} not in tensor_split`);
      out[job.id] = d.weights_bytes;
    } else if (job.metric === "active_weights_bytes") {
      out[job.id] = weightsBytes(activeParams(i.model), i.weight_bpw ?? NaN);
    } else if (job.metric === "decode_tokens_per_s") {
      if (!i.decode_fit) throw new Error("no decode fit available for this runtime/hardware/quant");
      const kv = kvCacheBytes(i.model, i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype, i.n_ubatch, i.swa_full, i.kv_unified);
      out[job.id] = decodeTps(weightsBytes(activeParams(i.model), i.weight_bpw ?? NaN), kv, i.bandwidth_gbs ?? NaN, i.decode_fit);
    } else if (job.metric.startsWith("vllm_")) {
      const r = simulateConcurrency({
        model: i.model, weightBpw: i.weight_bpw ?? NaN, includeMtp: i.include_mtp, kvDtype: i.kv_dtype ?? "f16",
        memoryGb: i.memory_gb ?? NaN, gpuMemoryUtilization: i.gpu_memory_utilization ?? NaN, blockSize: i.block_size, tensorParallel: i.tensor_parallel_size,
        users: i.users ?? NaN, promptTokens: i.prompt_tokens ?? NaN, outputTokens: i.output_tokens ?? NaN, bandwidthGBs: i.bandwidth_gbs, relErr: 0,
      });
      const v = { vllm_kv_pool_blocks: r.totalBlocks.typical, vllm_users_served: r.usersServed.typical, vllm_decode_tokens_per_s_per_user: r.perUserTps?.typical }[job.metric];
      if (v == null) throw new Error(`metric ${job.metric} not handled by cli`);
      out[job.id] = v;
    } else {
      out[job.id] = { error: `metric ${job.metric} not handled by cli` };
    }
  } catch (e) {
    out[job.id] = { error: (e as Error).message };
  }
}
process.stdout.write(JSON.stringify(out));
