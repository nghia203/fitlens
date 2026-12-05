// Reads a JSON array of {id, input, metric} from stdin and prints {id: value | {error}}.
// Used by tools/accuracy.py to cross-check the TypeScript engine against tools/refmodel.py.
import { activeParams, kvCacheBytes, recurrentStateBytes, weightParams, weightsBytes, type IndexerDtype, type KvDtype, type ModelShape } from "./memory.ts";

interface Job {
  id: string;
  metric: string;
  input: {
    model: ModelShape;
    kv_dtype?: KvDtype;
    indexer_dtype?: IndexerDtype;
    context_tokens?: number;
    sequences?: number;
    weight_bpw?: number;
    include_mtp?: boolean;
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
      out[job.id] = kvCacheBytes(i.model, i.context_tokens ?? 4096, i.sequences ?? 1, i.kv_dtype ?? "f16", i.indexer_dtype);
    } else if (job.metric === "weights_bytes") {
      out[job.id] = weightsBytes(weightParams(i.model, i.include_mtp ?? false), i.weight_bpw ?? NaN);
    } else if (job.metric === "recurrent_state_bytes") {
      out[job.id] = recurrentStateBytes(i.model, i.sequences ?? 1);
    } else if (job.metric === "active_weights_bytes") {
      out[job.id] = weightsBytes(activeParams(i.model), i.weight_bpw ?? NaN);
    } else {
      out[job.id] = { error: `metric ${job.metric} not handled by cli` };
    }
  } catch (e) {
    out[job.id] = { error: (e as Error).message };
  }
}
process.stdout.write(JSON.stringify(out));
