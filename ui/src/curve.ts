// View 2 "Context tối đa là bao nhiêu?": pure functions on top of fitMemory. No memory formula here:
// every byte comes from engine/src/fit.ts; this file only bisects and samples it. Runs in the worker.
import { fitMemory, type FitInput, type FitResult } from "../../engine/src/fit.ts";
import type { Range } from "../../engine/src/memory.ts";

export const TITLE = "Context tối đa là bao nhiêu?";

export type Bound = keyof Range; // low = optimistic edge of the band, high = pessimistic edge
export interface MaxContext {
  // Largest context (tokens) whose used.<bound> <= capacity; null if even 1 token does not fit.
  // capped = true when the optimistic crossing equals the model's max_context, i.e. memory is not the limit.
  low: number | null; typical: number | null; high: number | null; capped: boolean; modelMax: number;
}
export interface Point { ctx: number; weights: number; recurrent: number; kv: number; used: Range }
export interface CurveResult { max: MaxContext; points: Point[]; xMax: number; at: FitResult }

const at = (i: FitInput, ctx: number) => fitMemory({ ...i, contextTokens: ctx });

// Greatest ctx in [1, hi] with used[bound] <= capacity (used is non-decreasing in ctx), by bisection.
export function maxContext(i: FitInput, bound: Bound, hi: number): number | null {
  const ok = (c: number) => { const r = at(i, c); return r.used[bound] <= r.capacityBytes; };
  if (!ok(1)) return null;
  let lo = 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ok(mid)) lo = mid; else hi = mid - 1;
  }
  return lo;
}

export function buildCurve(i: FitInput, modelMax: number, samples = 64): CurveResult {
  const m = { low: maxContext(i, "low", modelMax), typical: maxContext(i, "typical", modelMax), high: maxContext(i, "high", modelMax) };
  const capped = m.low === modelMax;
  // x-axis reaches 25% past the optimistic crossing so the curve is seen crossing the capacity line.
  const xMax = capped ? modelMax : Math.min(modelMax, Math.max(1024, Math.ceil(((m.low ?? 1) * 1.25) / 1024) * 1024));
  const points: Point[] = [];
  for (let k = 0; k <= samples; k++) {
    const ctx = Math.max(1, Math.round((xMax * k) / samples));
    const r = at(i, ctx);
    points.push({ ctx, weights: r.weights.typical, recurrent: r.recurrent?.typical ?? 0, kv: r.kv.typical, used: r.used });
  }
  return { max: { ...m, capped, modelMax }, points, xMax, at: at(i, i.contextTokens) };
}

export const tok = (n: number) => (n >= 1024 ? `${+(n / 1024).toFixed(1)}K` : String(n));

// Headline of view 2 (also one row of view 8): verdict colour + sentence for the max-context result.
export function maxContextText(max: MaxContext): { verdict: "fits" | "tight" | "no_fit"; text: string } {
  return max.low == null ? { verdict: "no_fit", text: "Không vừa ngay cả với 1 token context" }
    : max.capped ? { verdict: "fits", text: `Vừa đủ cho toàn bộ context của model (${tok(max.modelMax)} token) — bộ nhớ không phải giới hạn` }
    : max.typical == null ? { verdict: "tight", text: `Theo ước tính điển hình thì không vừa; chỉ phía lạc quan của dải sai số mới vừa, tối đa ${tok(max.low)} token` }
    : { verdict: "tight", text: `Context tối đa: khoảng ${tok(max.typical)} token (${max.high == null ? "cận trên của dải sai số đã không vừa" : `từ ${tok(max.high)}`} đến ${tok(max.low)} token theo dải sai số)` };
}
