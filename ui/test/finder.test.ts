// Reverse search tests on profiles read from disk: Qwen3.6-27B and its FP8 build (same weights), Gemma 4 31B, DeepSeek-V4-Flash,
// on a 24 GB and an 80 GB card.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { maxContext } from "../src/curve.ts";
import { fitOnGpus } from "../src/gpugrid.ts";
import { fitInput, type UiData } from "../src/fitbar.ts";
import { AUTO, AUTO_MAX, autoQuants, baseName, buildFinder, counts, groupVariants, matches, quantsDesc, sharedUnverified, sortRows, type FinderConfig } from "../src/finder.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const rec = (f: string) => { const m = read(`data/models/${f}.json`); return { id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }; };
const quant = read("data/quant/llama-cpp-gguf.json");
const data: UiData = {
  relErr: { value: 0.05, label: "test", source: "test" },
  models: ["qwen--qwen3.6-27b", "qwen--qwen3.6-27b-fp8", "google--gemma-4-31b-it", "deepseek-ai--deepseek-v4-flash"].map(rec),
  hardware: ["nvidia-rtx-4090", "nvidia-h100-sxm"].map((id) => read(`data/hardware/${id}.json`)),
  quants: Object.entries(quant.entries).map(([id, entry]) => ({ id, measured_on: quant.measured_on, entry: entry as never })),
};
const cfg = (hw: string, over: Partial<FinderConfig> = {}): FinderConfig => ({ hw, kv: "f16", ctx: 32768, seq: 1, quant: AUTO, ...over });

test("re-packaged builds of the same weights share one row", () => {
  assert.equal(baseName("Qwen/Qwen3.6-27B-FP8"), "qwen3.6-27b");
  assert.equal(baseName("nvidia/Qwen3.8-27B-NVFP4-QAD"), "qwen3.8-27b");
  assert.equal(baseName("google/gemma-4-31B-it-qat-q4_0-unquantized"), "gemma-4-31b-it");
  const g = groupVariants(data.models);
  assert.equal(g.length, 3);
  const qwen = g.find((x) => x.main.id === "Qwen/Qwen3.6-27B")!;
  assert.deepEqual(qwen.variants, ["Qwen/Qwen3.6-27B-FP8"]);
});

test("auto picks the highest quant up to Q8_0 that surely fits, and the row agrees with a direct fitMemory call", () => {
  const order = autoQuants(data);
  assert.ok(!order.includes("F16") && order[0] === AUTO_MAX);
  for (const hw of ["nvidia-rtx-4090", "nvidia-h100-sxm"]) {
    for (const r of buildFinder(data, cfg(hw))) {
      const direct = fitMemory(fitInput(data, { model: r.model, hw, quant: r.quant, kv: "f16", ctx: r.ctx, seq: 1 }));
      assert.equal(r.verdict, direct.verdict);
      assert.equal(r.fit.used.typical, direct.used.typical);
      if (r.verdict === "fits") {
        // every better quant in the auto list does not surely fit
        for (const q of order.slice(0, order.indexOf(r.quant))) {
          assert.notEqual(fitMemory(fitInput(data, { model: r.model, hw, quant: q, kv: "f16", ctx: r.ctx, seq: 1 })).verdict, "fits");
        }
      }
    }
  }
});

test("a fixed quant is used as given, F16 included", () => {
  const rows = buildFinder(data, cfg("nvidia-h100-sxm", { quant: "F16" }));
  assert.ok(rows.length > 0 && rows.every((r) => r.quant === "F16"));
});

test("longest context is the curve view's bisection at the row's quant, never above the model's maximum", () => {
  for (const r of buildFinder(data, cfg("nvidia-rtx-4090"))) {
    const i = fitInput(data, { model: r.model, hw: "nvidia-rtx-4090", quant: r.quant, kv: "f16", ctx: r.ctx, seq: 1 });
    assert.equal(r.maxCtx.sure, maxContext(i, "high", r.maxCtx.modelMax));
    assert.equal(r.maxCtx.typical, maxContext(i, "typical", r.maxCtx.modelMax));
    if (r.maxCtx.sure != null) assert.ok(r.maxCtx.sure <= r.maxCtx.typical! && r.maxCtx.typical! <= r.maxCtx.modelMax);
    if (r.verdict === "fits") assert.ok(r.maxCtx.sure! >= r.ctx);
  }
});

test("a 24 GB card does not hold DeepSeek-V4-Flash; an 80 GB card fits more models than a 24 GB one", () => {
  const small = buildFinder(data, cfg("nvidia-rtx-4090")), big = buildFinder(data, cfg("nvidia-h100-sxm"));
  assert.equal(small.find((r) => r.model === "deepseek-ai/DeepSeek-V4-Flash")!.verdict, "no_fit");
  assert.ok(counts(big).fits >= counts(small).fits);
  // no fit: the row is about the smallest quant, so it says how far off the cheapest option is
  assert.equal(small.find((r) => r.model === "deepseek-ai/DeepSeek-V4-Flash")!.quant, quantsDesc(data).filter((q) => autoQuants(data).includes(q)).at(-1));
});

test("speed is a ceiling without a measured fit, and the ceiling falls as the context grows", () => {
  const a = buildFinder(data, cfg("nvidia-rtx-4090", { ctx: 4096 })), b = buildFinder(data, cfg("nvidia-rtx-4090", { ctx: 131072 }));
  const qa = a.find((r) => r.model === "Qwen/Qwen3.6-27B")!, qb = b.find((r) => r.model === "Qwen/Qwen3.6-27B" && r.quant === qa.quant);
  assert.equal(qa.speed?.kind, "ceiling");
  if (qb) assert.ok(qb.speed!.value.typical < qa.speed!.value.typical);
});

test("sorting keeps fits first and orders inside the group; the text filter needs every word", () => {
  const rows = buildFinder(data, cfg("nvidia-h100-sxm"));
  for (const key of ["size", "speed", "ctx"] as const) {
    const s = sortRows(rows, key), rank = { fits: 0, tight: 1, no_fit: 2 };
    for (let i = 1; i < s.length; i++) assert.ok(rank[s[i - 1].verdict] <= rank[s[i].verdict]);
  }
  const bySize = sortRows(rows, "size").filter((r) => r.verdict === "fits");
  for (let i = 1; i < bySize.length; i++) assert.ok((bySize[i - 1].params ?? 0) >= (bySize[i].params ?? 0));
  const q = rows.find((r) => r.model === "Qwen/Qwen3.6-27B")!;
  assert.ok(matches(q, "qwen 27b") && matches(q, "fp8") && !matches(q, "gemma"));
});

test("a context above the model's maximum is cut and flagged", () => {
  const r = buildFinder(data, cfg("nvidia-h100-sxm", { ctx: 4_000_000 })).find((x) => x.model === "Qwen/Qwen3.6-27B")!;
  assert.equal(r.ctx, r.maxCtx.modelMax);
  assert.equal(r.ctxCut, true);
});

test("the original release represents its group, and shared unverified inputs are named once", () => {
  const recs = [{ id: "nvidia/Nano-30B-BF16" }, { id: "nvidia/Nano-30B-FP8" }, { id: "nvidia/Nano-30B-NVFP4" }]
    .map(({ id }) => ({ id, status: "verified", attention: "gqa" as const, fields: { params_total: { value: 3e10, method: "t", status: "verified" } } }));
  assert.equal(groupVariants(recs)[0].main.id, "nvidia/Nano-30B-BF16");
  const withBase = [...recs, { ...recs[0], id: "nvidia/Nano-30B" }];
  assert.equal(groupVariants(withBase)[0].main.id, "nvidia/Nano-30B");
  const q = data.quants.find((x) => x.entry.status === "provisional");
  if (q) assert.ok(sharedUnverified(data, "nvidia-rtx-4090", [q.id]).some((s) => s.includes(q.id)));
});

test("two identical GPUs: each row is fitOnGpus' verdict and longest context, and never a lower quant than one GPU", () => {
  const order = autoQuants(data), one = buildFinder(data, cfg("nvidia-rtx-4090"));
  const two = buildFinder(data, cfg("nvidia-rtx-4090", { ngpu: 2 }));
  assert.deepEqual(two.map((r) => r.model), one.map((r) => r.model));
  for (const r of two) {
    const i = fitInput(data, { model: r.model, hw: "nvidia-rtx-4090", quant: r.quant, kv: "f16", ctx: r.ctx, seq: 1 });
    assert.equal(r.verdict, fitOnGpus(i, 2).fit.verdict, r.model);
    assert.equal(r.fit.capacityBytes, 2 * fitMemory(i).capacityBytes, r.model);
    assert.equal(r.maxCtx.typical, maxContext(i, "typical", r.maxCtx.modelMax, 2), r.model);
    const was = one.find((x) => x.model === r.model)!;
    assert.ok(order.indexOf(r.quant) <= order.indexOf(was.quant), `${r.model}: ${was.quant} → ${r.quant}`);
  }
  assert.ok(two.some((r, k) => order.indexOf(r.quant) < order.indexOf(one[k].quant)), "a second card buys a higher quant somewhere");
});
