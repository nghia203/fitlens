// "Does it fit?" — combines existing formulas into one result for the stacked VRAM bar.
// No new memory formula here. Runtime compute buffers / activations are not modelled yet and are NOT included.
import {
  asRange, checkRelErr, EngineError, errFor, kvCacheBytes, mtpKvBytes, recurrentStateBytes, sumRanges, weightParams, weightsBytes,
  type KvDtype, type ModelShape, type Range, type RelErr,
} from "./memory.ts";
import { deviceWeights } from "./split.ts";

export interface FitInput {
  model: ModelShape;
  weightBpw: number;
  includeMtp?: boolean; // GGUF kept the MTP head (default false: language model only)
  kvDtype: KvDtype;
  contextTokens: number;
  sequences: number;
  kvUnified?: boolean; // false = llama.cpp --no-kv-unified (needs nUbatch): one KV stream per sequence; absent = unified
  swaFull?: boolean; // llama.cpp --swa-full (needs nUbatch): sliding layers keep the whole context
  nUbatch?: number; // llama.cpp -ub: sliding layers get its padded SWA cache; absent = idealised min(context, window)
  memoryGb: number; // vendor GB (1e9 bytes)
  gpuMemoryFraction?: number; // e.g. unified memory usable by the GPU by default
  relErr: RelErr;
}

export type Verdict = "fits" | "tight" | "no_fit";

export interface FitResult {
  capacityBytes: number;
  // Weights on the GPU with every layer offloaded (llama.cpp -ngl all, one GPU): the input embedding and Gemma 4's
  // Per-Layer Embeddings stay on the CPU, a tied model gets a copy of the embedding with the output. Whole model when the
  // profile lacks the placement params (gpuWeightsExact = false).
  weights: Range;
  gpuWeightsExact: boolean;
  // Weights llama.cpp keeps in system RAM (not in `used`); null when the placement is unknown.
  cpuWeights: Range | null;
  kv: Range;
  // Fixed-size state of linear_attention layers; null when the profile lacks the Gated DeltaNet sizes (not counted in used).
  recurrent: Range | null;
  used: Range;
  free: Range; // capacity - used; negative means over capacity
  verdict: Verdict;
}

export function fitMemory(i: FitInput): FitResult {
  if (!(i.memoryGb > 0)) throw new EngineError("memory_gb must be positive");
  checkRelErr(i.relErr);
  const capacityBytes = i.memoryGb * 1e9 * (i.gpuMemoryFraction ?? 1);
  // shortcut: on unified memory the CPU part shares the same RAM, outside the GPU fraction; not checked against total RAM yet.
  const placed = deviceWeights(i.model, i.model.num_hidden_layers + 1, [1], i.weightBpw);
  const mtp = i.includeMtp ? weightsBytes(weightParams(i.model, true) - weightParams(i.model), i.weightBpw) : 0; // MTP layers go with the GPU layers
  const w = placed ? placed[1].weights_bytes + mtp : weightsBytes(weightParams(i.model, i.includeMtp ?? false), i.weightBpw);
  const kv = kvCacheBytes(i.model, i.contextTokens, i.sequences, i.kvDtype, i.kvDtype, i.nUbatch, i.swaFull, i.kvUnified) + (i.includeMtp ? mtpKvBytes(i.model, i.contextTokens, i.sequences, i.kvDtype) : 0); // validates layer_types first
  let rec: number | null = null;
  try {
    rec = recurrentStateBytes(i.model, i.sequences);
  } catch (e) {
    if (!(e instanceof EngineError)) throw e; // only reason left: linear_* sizes missing from the profile
  }
  const weights = asRange(w, errFor(i.relErr, "weights"));
  const cpuWeights = placed ? asRange(placed[0].weights_bytes, errFor(i.relErr, "weights")) : null;
  const kvR = asRange(kv, errFor(i.relErr, "kv"));
  const recurrent = rec == null ? null : asRange(rec, errFor(i.relErr, "recurrent"));
  const used = sumRanges(recurrent ? [weights, kvR, recurrent] : [weights, kvR]);
  const verdict: Verdict = used.high <= capacityBytes ? "fits" : used.low > capacityBytes ? "no_fit" : "tight";
  return {
    capacityBytes,
    weights,
    gpuWeightsExact: placed != null,
    cpuWeights,
    kv: kvR,
    recurrent,
    used,
    free: { low: capacityBytes - used.high, typical: capacityBytes - used.typical, high: capacityBytes - used.low },
    verdict,
  };
}
