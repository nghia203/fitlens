// View 3 "Nên chọn quant nào?": pure view-model. One fitMemory call per cell (run in the worker); nothing is computed here.
import type { FitInput, FitResult, Verdict } from "../../engine/src/fit.ts";
import { buildView, fitInput, fmt, type Config, type Detail, type UiData, type Unit } from "./fitbar.ts";
import { t } from "./i18n.ts";
import { quantsFor } from "./gguf.ts";

export const TITLE = () => t("Nên chọn quant nào?", "Which quant should I pick?");
// Grid steps (4K ... 256K), cut at the model's max_context. The limits come from the profile, not from here.
export const CONTEXT_STEPS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];

// Text symbols so the verdict never depends on colour alone; "tight" also gets a dashed border (uncertainty).
export const SYMBOL: Record<Verdict, string> = { fits: "✓", tight: "≈", no_fit: "✗" };
export const VERDICT_LABEL = (): Record<Verdict, string> => ({
  fits: t("Vừa (cả cận trên vẫn dưới dung lượng)", "Fits (even the upper bound is below capacity)"),
  tight: t("Sát ngưỡng (cận dưới vừa, cận trên không: verdict phụ thuộc sai số)", "Borderline (the lower bound fits, the upper does not: the verdict depends on the error)"),
  no_fit: t("Không vừa (cả cận dưới đã vượt dung lượng)", "Doesn't fit (even the lower bound is over capacity)"),
});

export interface Cell {
  quant: string; ctx: number; verdict: Verdict; uncertain: boolean; symbol: string;
  typical: string; range: string; unverified: boolean; details: Record<string, Detail>;
}
export interface Matrix { title: string; quants: string[]; contexts: number[]; cells: Cell[][] /* [row=quant][col=ctx] */; }

export function axes(d: UiData, c: Config): { quants: string[]; contexts: number[] } {
  const max = d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined;
  const q = new Map(quantsFor(d.quants, c.model).map((x) => [x.id, x.entry.value as number]));
  return {
    quants: [...q.keys()].sort((a, b) => q.get(a)! - q.get(b)!),
    contexts: CONTEXT_STEPS.filter((n) => max == null || n <= max),
  };
}

export const cellConfig = (c: Config, quant: string, ctx: number): Config => ({ ...c, quant, ctx });

// Row-major inputs for the worker: quants × contexts.
export function gridInputs(d: UiData, c: Config): FitInput[] {
  const { quants, contexts } = axes(d, c);
  return quants.flatMap((q) => contexts.map((n) => fitInput(d, cellConfig(c, q, n))));
}

export function buildMatrix(d: UiData, c: Config, results: FitResult[], unit: Unit): Matrix {
  const { quants, contexts } = axes(d, c);
  const cells = quants.map((quant, i) => contexts.map((ctx, j): Cell => {
    const r = results[i * contexts.length + j];
    const cc = cellConfig(c, quant, ctx);
    const v = buildView(d, cc, r, unit);
    return {
      quant, ctx, verdict: r.verdict, uncertain: r.verdict === "tight", symbol: SYMBOL[r.verdict],
      typical: fmt(r.used.typical, unit),
      range: `${fmt(r.used.low, unit)} – ${fmt(r.used.high, unit)}`,
      unverified: v.unverified,
      details: { ...v.details },
    };
  }));
  return { title: TITLE(), quants, contexts, cells };
}
