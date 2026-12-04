// Snapshot of view 1 for a configuration taken from data/golden (memory-llamacpp-qwen3-32b-q8-0-32k).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { buildView, fitInput, TITLE, type Config, type UiData } from "../src/fitbar.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/memory-llamacpp-qwen3-32b-q8-0-32k.json");
const model = read("data/models/qwen--qwen3-32b.json");
const quant = read("data/quant/llama-cpp-gguf.json");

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

test("view 1 KV segment matches the golden measurement within tolerance", () => {
  const kv = fitMemory(fitInput(data, cfg("nvidia-rtx-5090"))).kv.typical;
  assert.ok(Math.abs(kv - golden.expected.value) / golden.expected.value * 100 <= golden.tolerance_pct);
});

const inputs = (hw: string) => Object.fromEntries(Object.entries(view(hw).details)
  .map(([k, d]) => [k, d.inputs.map((i) => `${i.name}=${i.value}|${i.status ?? ""}`)]));

test("view 1 snapshot on RTX 5090: tight", () => {
  const v = view("nvidia-rtx-5090");
  assert.equal(v.title, TITLE);
  assert.equal(v.verdict, "tight");
  assert.equal(v.verdictText, "Sát ngưỡng — dung lượng nằm trong khoảng sai số");
  assert.equal(v.unverified, true); // memory_gb and Q8_0 bpw are provisional
  assert.deepEqual(v.segments.map((s) => [s.part, s.label, s.text]), [
    ["weights", "Trọng số", "24.3 GiB – 40.5 GiB (điển hình 32.4 GiB)"],
    ["kv", "KV cache", "3.2 GiB – 5.3 GiB (điển hình 4.3 GiB)"],
  ]); // used.typical > capacity, so no free segment
  assert.equal(v.details.overhead.formula, "chưa mô hình hoá");
  assert.deepEqual(v.details.overhead.inputs, []);
  assert.deepEqual(inputs("nvidia-rtx-5090"), {
    weights: ["params_total=32762123264|verified", "bpw (Q8_0, đo trên meta-llama/Llama-3.1-8B)=8.5008 bits/weight|provisional", "relErr=±25%|"],
    kv: ["num_hidden_layers=64|verified", "num_key_value_heads=8|verified", "head_dim=128|verified",
      "kv_dtype=q8_0|", "context_tokens=32768|", "sequences=1|", "relErr=±25%|"],
    overhead: [],
    free: ["memory_gb=32 GB|provisional", "relErr=±25%|"],
  });
  assert.ok(v.details.free.inputs[0].sources?.[0].url.startsWith("https://"));
});

test("view 1 snapshot on H100: fits", () => {
  const v = view("nvidia-h100-sxm");
  assert.equal(v.verdict, "fits");
  assert.deepEqual(v.segments.map((s) => [s.part, s.text]), [
    ["weights", "24.3 GiB – 40.5 GiB (điển hình 32.4 GiB)"],
    ["kv", "3.2 GiB – 5.3 GiB (điển hình 4.3 GiB)"],
    ["free", "28.7 GiB – 47.0 GiB (điển hình 37.8 GiB)"],
  ]);
  assert.equal(v.segments[2].to, v.capacity);
});
