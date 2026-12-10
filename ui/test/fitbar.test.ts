// Snapshot of view 1 for a configuration taken from data/golden (memory-llamacpp-qwen3-6-27b-q8-0-131072x2).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { buildView, clampContext, fitInput, rangeText, TITLE, type Config, type UiData } from "../src/fitbar.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/memory-llamacpp-qwen3-6-27b-q8-0-131072x2.json");
const goldenRec = read("data/golden/memory-llamacpp-qwen3-6-27b-recurrent-2seq-22817.json");
const profile = read("data/models/qwen--qwen3.6-27b.json");
const quant = read("data/quant/llama-cpp-gguf.json");

// Fields tools/hf_fetch.py now emits (values from Qwen/Qwen3.6-27B config.json + safetensors headers at the pinned
// revision). Until the profile is re-fetched they come from here; afterwards the profile's own fields win.
const src = [{ url: `https://huggingface.co/Qwen/Qwen3.6-27B/tree/${profile.revision}`, retrieved_at: "2026-12-05" }];
const pending = (value: number) => ({ value, method: "file_metadata", status: "provisional", sources: src });
const model = { ...profile, fields: {
  params_language: pending(26895998464), linear_conv_kernel_dim: pending(4), linear_num_key_heads: pending(16),
  linear_key_head_dim: pending(128), linear_num_value_heads: pending(48), linear_value_head_dim: pending(128),
  ...profile.fields,
} };

// Same shape tools/build_ui_data.py emits. relErr fixed here so the snapshot does not move with accuracy reports.
const data: UiData = {
  relErr: { value: 0.25, label: "sai số theo cổng, chưa đo", source: "test" },
  models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }],
  hardware: ["nvidia-rtx-5090", "nvidia-h100-sxm"].map((id) => read(`data/hardware/${id}.json`)),
  quants: [{ id: "Q8_0", measured_on: quant.measured_on, entry: quant.entries.Q8_0 }],
};
const cfg = (hw: string): Config => ({ model: golden.input.model.ref, hw, quant: "Q8_0", kv: golden.input.kv_dtype,
  ctx: golden.input.context_tokens, seq: golden.input.sequences });
const view = (hw: string) => buildView(data, cfg(hw), fitMemory(fitInput(data, cfg(hw))), "GiB");

test("view 1 KV and recurrent segments match the golden measurements within tolerance", () => {
  const r = fitMemory(fitInput(data, cfg("nvidia-rtx-5090")));
  assert.ok(Math.abs(r.kv.typical - golden.expected.value) / golden.expected.value * 100 <= golden.tolerance_pct);
  assert.equal(goldenRec.input.sequences, golden.input.sequences);
  const rec = r.recurrent!.typical;
  assert.ok(Math.abs(rec - goldenRec.expected.value) / goldenRec.expected.value * 100 <= goldenRec.tolerance_pct);
});

const inputs = (hw: string) => Object.fromEntries(Object.entries(view(hw).details)
  .map(([k, d]) => [k, d.inputs.map((i) => `${i.name}=${i.value}|${i.status ?? ""}`)]));

test("view 1 snapshot on RTX 5090: tight", () => {
  const v = view("nvidia-rtx-5090");
  assert.equal(v.title, TITLE);
  assert.equal(v.verdict, "tight");
  assert.equal(v.verdictText, "Sát ngưỡng: tuỳ sai số");
  assert.equal(v.unverified, true); // Q8_0 bpw is still provisional
  assert.deepEqual(v.segments.map((s) => [s.part, s.label, s.text]), [
    ["weights", "Trọng số", "25.4 GiB (19.0 – 31.7)"],
    ["kv", "KV cache", "8.5 GiB (6.4 – 10.6)"],
    ["recurrent", "Trạng thái hồi quy", "0.3 GiB (0.2 – 0.4)"],
  ]); // used.typical > capacity, so no free segment
  assert.equal(v.details.overhead.formula, "chưa mô hình hoá");
  assert.deepEqual(v.details.overhead.inputs, []);
  assert.deepEqual(inputs("nvidia-rtx-5090"), {
    weights: ["params_per_layer=[64 mục]|verified", "params_embedding=1271398400 params|verified", "params_output=1271403520 params|verified",
      "tie_word_embeddings=false|verified", "bpw (Q8_0, đo trên meta-llama/Llama-3.1-8B)=8.5008 bits/weight|provisional", "relErr=±25%|"],
    kv: ["num_hidden_layers=64|verified", "num_key_value_heads=4|verified", "head_dim=256|verified", "layer_types=[64 mục]|verified",
      "kv_dtype=q8_0|", "context_tokens=131072|", "sequences=2|", "relErr=±25%|"],
    recurrent: ["layer_types=[64 mục]|verified", "linear_conv_kernel_dim=4|verified", "linear_num_key_heads=16|verified",
      "linear_key_head_dim=128|verified", "linear_num_value_heads=48|verified", "linear_value_head_dim=128|verified",
      "sequences=2|", "relErr=±25%|"],
    overhead: [],
    free: ["memory_gb=32 GB|verified", "relErr=±25%|"],
  });
  assert.ok(v.details.free.inputs[0].sources?.[0].url.startsWith("https://"));
});

test("view 1 snapshot on H100: fits", () => {
  const v = view("nvidia-h100-sxm");
  assert.equal(v.verdict, "fits");
  assert.deepEqual(v.segments.map((s) => [s.part, s.text]), [
    ["weights", "25.4 GiB (19.0 – 31.7)"],
    ["kv", "8.5 GiB (6.4 – 10.6)"],
    ["recurrent", "0.3 GiB (0.2 – 0.4)"],
    ["free", "40.4 GiB (31.8 – 48.9)"],
  ]);
  assert.equal(v.segments[3].to, v.capacity);
  assert.equal(v.segments[2].to, v.segments[3].from);
});

test("context above the model's max_context is cut, with a note", () => {
  const max = data.models[0].fields.max_context.value as number;
  const c = { model: data.models[0].id, ctx: max + 1 };
  assert.match(clampContext(data, c), /tối đa của model/);
  assert.equal(c.ctx, max);
  assert.equal(clampContext(data, c), "");
});

test("rangeText: typical first, shared unit once, one number when the ends match", () => {
  assert.equal(rangeText("3.7 token/s", "3.9 token/s", "4.2 token/s"), "3.9 token/s (3.7 – 4.2)");
  assert.equal(rangeText("921.6 kB", "1.0 MB", "1.1 MB"), "1.0 MB (921.6 kB – 1.1 MB)");
  assert.equal(rangeText("2.2 MB", "2.2 MB", "2.2 MB"), "2.2 MB");
  assert.equal(rangeText("3", "6", "8"), "6 (3 – 8)");
});
