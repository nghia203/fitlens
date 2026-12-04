// "Does it fit?" — combines existing formulas into one result for the stacked VRAM bar.
// No new memory formula here: overhead/activations are not modelled yet and are NOT included.
import { asRange, EngineError, kvCacheBytes, weightsBytes, type KvDtype, type ModelShape, type Range } from "./memory.ts";

export interface FitInput {
  model: ModelShape;
  weightBpw: number;
  kvDtype: KvDtype;
  contextTokens: number;
  sequences: number;
  memoryGb: number; // vendor GB (1e9 bytes)
  gpuMemoryFraction?: number; // e.g. unified memory usable by the GPU by default
  relErr: number;
}

export type Verdict = "fits" | "tight" | "no_fit";

export interface FitResult {
  capacityBytes: number;
  weights: Range;
  kv: Range;
  used: Range;
  free: Range; // capacity - used; negative means over capacity
  verdict: Verdict;
}

export function fitMemory(i: FitInput): FitResult {
  if (!(i.memoryGb > 0)) throw new EngineError("memory_gb must be positive");
  if (!(i.relErr >= 0 && i.relErr < 1)) throw new EngineError("relErr must be in [0, 1)");
  const capacityBytes = i.memoryGb * 1e9 * (i.gpuMemoryFraction ?? 1);
  const w = weightsBytes(i.model.params_total ?? NaN, i.weightBpw);
  const kv = kvCacheBytes(i.model, i.contextTokens, i.sequences, i.kvDtype);
  const used = asRange(w + kv, i.relErr);
  const verdict: Verdict = used.high <= capacityBytes ? "fits" : used.low > capacityBytes ? "no_fit" : "tight";
  return {
    capacityBytes,
    weights: asRange(w, i.relErr),
    kv: asRange(kv, i.relErr),
    used,
    free: { low: capacityBytes - used.high, typical: capacityBytes - used.typical, high: capacityBytes - used.low },
    verdict,
  };
}
