// View 2 "Context tối đa là bao nhiêu?": pure functions on top of fitMemory. No memory formula here:
// every byte comes from engine/src/fit.ts; this file only bisects and samples it. Runs in the worker.
// On n identical GPUs (n > 1) a context fits when the sum and every GPU of llama.cpp's layer split fit (fitOnGpus, gpugrid.ts).
import { fitMemory, type FitInput, type FitResult } from "../../engine/src/fit.ts";
import { fitOnGpus, fitsAt } from "./gpugrid.ts";
import type { Range } from "../../engine/src/memory.ts";
import { rangeText } from "./fitbar.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Context tối đa là bao nhiêu?", "How long can the context be?");

export type Bound = keyof Range; // low = optimistic edge of the band, high = pessimistic edge
export interface MaxContext {
  // Largest context (tokens) whose used.<bound> <= capacity; null if even 1 token does not fit.
  // capped = true when the optimistic crossing equals the model's max_context, i.e. memory is not the limit.
  low: number | null; typical: number | null; high: number | null; capped: boolean; modelMax: number;
}
export interface Point { ctx: number; weights: number; recurrent: number; kv: number; used: Range }
// points are sums, the same on any number of GPUs; on a GPU stack one GPU fills first, so max can sit left of where the sums meet capacity.
export interface CurveResult { max: MaxContext; points: Point[]; xMax: number; at: FitResult }

const at = (i: FitInput, ctx: number, n: number) => fitOnGpus({ ...i, contextTokens: ctx }, n);

// Greatest ctx in [1, hi] with used[bound] <= capacity (used is non-decreasing in ctx), by bisection.
export function maxContext(i: FitInput, bound: Bound, hi: number, n = 1): number | null {
  const ok = (c: number) => fitsAt(at(i, c, n), bound);
  if (!ok(1)) return null;
  let lo = 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ok(mid)) lo = mid; else hi = mid - 1;
  }
  return lo;
}

export function buildCurve(i: FitInput, modelMax: number, n = 1, samples = 64): CurveResult {
  const m = { low: maxContext(i, "low", modelMax, n), typical: maxContext(i, "typical", modelMax, n), high: maxContext(i, "high", modelMax, n) };
  const capped = m.low === modelMax;
  // x-axis reaches 25% past the optimistic crossing so the curve is seen crossing the capacity line.
  const xMax = capped ? modelMax : Math.min(modelMax, Math.max(1024, Math.ceil(((m.low ?? 1) * 1.25) / 1024) * 1024));
  const points: Point[] = [];
  for (let k = 0; k <= samples; k++) {
    const ctx = Math.max(1, Math.round((xMax * k) / samples));
    const r = fitMemory({ ...i, contextTokens: ctx });
    points.push({ ctx, weights: r.weights.typical, recurrent: r.recurrent?.typical ?? 0, kv: r.kv.typical, used: r.used });
  }
  return { max: { ...m, capped, modelMax }, points, xMax, at: at(i, i.contextTokens, n).fit };
}

export const tok = (n: number) => (n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));

// Headline of view 2 (also one row of view 8): verdict colour + sentence for the max-context result.
export function maxContextText(max: MaxContext): { verdict: "fits" | "tight" | "no_fit"; text: string } {
  return max.low == null ? { verdict: "no_fit", text: t("Không vừa, kể cả 1 token context", "Doesn't fit, not even 1 token of context") }
    : max.capped ? { verdict: "fits", text: t(`Vừa cả ${tok(max.modelMax)} token context của model`, `Fits the model's full ${tok(max.modelMax)}-token context`) }
    : max.typical == null ? { verdict: "tight", text: t(`Chỉ vừa nếu lạc quan: tối đa ${tok(max.low)} token`, `Fits only if optimistic: at most ${tok(max.low)} tokens`) }
    : { verdict: "tight", text: t(`Tối đa ≈ ${rangeText(max.high == null ? "0" : tok(max.high), tok(max.typical), tok(max.low))} token`, `At most ≈ ${rangeText(max.high == null ? "0" : tok(max.high), tok(max.typical), tok(max.low))} tokens`) };
}
