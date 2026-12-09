// "Does it fit?" — combines existing formulas into one result for the stacked VRAM bar.
// No new memory formula here. Runtime compute buffers / activations are not modelled yet and are NOT included.
import {
  asRange, checkRelErr, EngineError, errFor, kvCacheBytes, recurrentStateBytes, sumRanges, weightParams, weightsBytes,
  type KvDtype, type ModelShape, type Range, type RelErr,
} from "./memory.ts";

export interface FitInput {
  model: ModelShape;
  weightBpw: number;
  includeMtp?: boolean; // GGUF kept the MTP head (default false: language model only)
  kvDtype: KvDtype;
  contextTokens: number;
  sequences: number;
  nUbatch?: number; // llama.cpp -ub: sliding layers get its padded SWA cache; absent = idealised min(context, window)
  memoryGb: number; // vendor GB (1e9 bytes)
  gpuMemoryFraction?: number; // e.g. unified memory usable by the GPU by default
  relErr: RelErr;
}

export type Verdict = "fits" | "tight" | "no_fit";

export interface FitResult {
  capacityBytes: number;
  weights: Range;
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
  const w = weightsBytes(weightParams(i.model, i.includeMtp ?? false), i.weightBpw);
  const kv = kvCacheBytes(i.model, i.contextTokens, i.sequences, i.kvDtype, i.kvDtype, i.nUbatch); // validates layer_types first
  let rec: number | null = null;
  try {
    rec = recurrentStateBytes(i.model, i.sequences);
  } catch (e) {
    if (!(e instanceof EngineError)) throw e; // only reason left: linear_* sizes missing from the profile
  }
  const weights = asRange(w, errFor(i.relErr, "weights"));
  const kvR = asRange(kv, errFor(i.relErr, "kv"));
  const recurrent = rec == null ? null : asRange(rec, errFor(i.relErr, "recurrent"));
  const used = sumRanges(recurrent ? [weights, kvR, recurrent] : [weights, kvR]);
  const verdict: Verdict = used.high <= capacityBytes ? "fits" : used.low > capacityBytes ? "no_fit" : "tight";
  return {
    capacityBytes,
    weights,
    kv: kvR,
    recurrent,
    used,
    free: { low: capacityBytes - used.high, typical: capacityBytes - used.typical, high: capacityBytes - used.low },
    verdict,
  };
}
