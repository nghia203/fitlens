// View 5 on the configuration of data/golden/formula-split-layer-kv-{cpu,gpu0}.json (-ngl 8 -ts 1,3, 10-layer GQA),
// plus a real profile (qwen3.5-35b-a3b, linear + full layers) for the recurrent state.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { UiData } from "../src/fitbar.ts";
import { buildGrid, cellDetails, cellText, gridInput, NO_DEVICE_WEIGHTS, spans, summary, TITLE, type GridConfig } from "../src/gpugrid.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const cpu = read("data/golden/formula-split-layer-kv-cpu.json");
const gpu0 = read("data/golden/formula-split-layer-kv-gpu0.json");
const quant = read("data/quant/llama-cpp-gguf.json");
const rtx = read("data/hardware/nvidia-rtx-5090.json");
const src = (f: string) => ({ url: `file://${f}`, retrieved_at: "2026-12-07" });
// params_total is a placeholder: the split goldens carry no weights, none asserted.
const synth = { ...cpu.input.model, params_total: 1e9 };
const data: UiData = {
  relErr: { value: 0.1, label: "test", source: "test" },
  models: [{ id: "synthetic", status: "verified", attention: synth.attention,
    fields: Object.fromEntries(Object.entries(synth).filter(([k]) => k !== "attention")
      .map(([k, v]) => [k, { value: v, method: "test", status: "verified", sources: [src(cpu.id)] }])) }],
  hardware: [rtx],
  quants: [{ id: "Q8_0", measured_on: quant.measured_on, entry: quant.entries.Q8_0 }],
};
const cfg: GridConfig = { model: "synthetic", quant: "Q8_0", kv: cpu.input.kv_dtype, ctx: cpu.input.context_tokens, seq: cpu.input.sequences,
  gpus: [rtx.id, rtx.id], ts: cpu.input.tensor_split, ngl: cpu.input.n_gpu_layers, ram: null };
const g = buildGrid(gridInput(data, cfg));

test("view 5 title is the question", () => assert.equal(TITLE, "Chia nhiều GPU hoặc offload thế nào?"));

test("view 5 snapshot: split-layer goldens", () => {
  assert.deepEqual(g.cells.map((c) => c.device), ["cpu", 0, 1]);
  assert.equal(g.cells[0].kv.typical, cpu.expected.value);
  assert.equal(g.cells[1].kv.typical, gpu0.expected.value);
  const t = g.cells.map((c) => cellText(data, cfg, c, "GB"));
  assert.deepEqual(t.map((x) => x.layers), ["3 layer (0–2)", "2 layer (3–4)", "5 layer (5–9) + layer output"]);
  assert.equal(t[1].name, `GPU 0: ${rtx.name} (chưa xác minh)`); // rtx-5090 record is provisional
  assert.equal(t[1].kv, "921.6 kB – 1.1 MB (điển hình 1.0 MB)");
  assert.equal(t[0].capacity, "chưa nhập");
  assert.deepEqual(g.cells.map((c) => c.verdict), ["no_capacity", "open", "open"]);
  assert.equal(t[1].weights, "chưa có theo thiết bị");
  assert.match(summary(data, cfg, g, "GB"), /^Không thiết bị nào tràn vì KV.*chưa xác minh$/);
});

test("view 5 details: split formula with llama.cpp source, weights not divided", () => {
  const d = cellDetails(data, cfg, g, 1, "GB");
  assert.ok(d.layers.inputs.some((i) => i.sources?.[0].url.includes("llama-model.cpp")));
  assert.equal(d.layers.inputs.find((i) => i.name === "tensor_split (-ts)")?.value, "1, 3");
  assert.ok(d.weights.note?.startsWith(NO_DEVICE_WEIGHTS));
  assert.equal(d.capacity.inputs.find((i) => i.name === "memory_gb")?.value, `${rtx.fields.memory_gb.value} GB`);
  // Without -ts the split follows memory_gb of each GPU.
  assert.equal(cellDetails(data, { ...cfg, ts: null }, g, 1, "GB").layers.inputs.find((i) => i.name === "tensor_split (-ts)")?.value,
    `${rtx.fields.memory_gb.value}, ${rtx.fields.memory_gb.value}`);
});

test("view 5 overflow: KV above the RAM given for offload", () => {
  const c = { ...cfg, ram: 0.001 }; // 1 MB of RAM < 1.536 MB of KV on the CPU
  const r = buildGrid(gridInput(data, c));
  assert.equal(r.cells[0].verdict, "no_fit");
  assert.match(summary(data, c, r, "GB"), /^Tràn: CPU \/ RAM/);
});

test("view 5 recurrent state per device on a linear + full model", () => {
  const model = read("data/models/qwen--qwen3.5-35b-a3b.json");
  const d: UiData = { ...data, models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }] };
  const c = { ...cfg, model: model.id, ctx: 4096, ngl: 999, ts: [1, 1] };
  const r = buildGrid(gridInput(d, c));
  assert.equal(r.cells[0].layers.length, 0);
  assert.ok(r.cells[1].recurrent && r.cells[1].recurrent.typical > 0);
  assert.notEqual(cellText(d, c, r.cells[1], "GB").recurrent, null);
});

test("view 5 weights per device: data/golden/formula-split-weights-{cpu,gpu1-output}.json", () => {
  const wc = read("data/golden/formula-split-weights-cpu.json"), w1 = read("data/golden/formula-split-weights-gpu1-output.json");
  const r = buildGrid({ fit: { model: wc.input.model, weightBpw: wc.input.weight_bpw, kvDtype: "f16", contextTokens: 1000, sequences: 1, relErr: 0 },
    gpus: [{ memoryGb: 1 }, { memoryGb: 0.02 }], ramGb: null, nGpuLayers: wc.input.n_gpu_layers, tensorSplit: wc.input.tensor_split });
  assert.equal(r.cells[0].weights?.typical, wc.expected.value);
  assert.equal(r.cells[2].weights?.typical, w1.expected.value);
  assert.deepEqual(r.cells.map((c) => c.verdict), ["no_capacity", "fits", "no_fit"]); // 25.9 MB of weights > 20 MB on GPU 1
});

test("view 5 real profile with per-layer sizes: every GPU fits, legend draws weights", () => {
  const model = read("data/models/qwen--qwen3.5-35b-a3b.json");
  const d: UiData = { ...data, models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }] };
  const c = { ...cfg, model: model.id, ctx: 4096, ngl: 999, ts: [1, 1] };
  const r = buildGrid(gridInput(d, c));
  assert.ok(r.cells.every((x) => x.weights));
  assert.deepEqual(r.cells.slice(1).map((x) => x.verdict), ["fits", "fits"]);
  const sum = r.cells.reduce((a, x) => a + x.weights!.typical, 0);
  assert.ok(Math.abs(sum - r.weights.typical) < 1, "untied: device weights add up to the whole model");
  assert.match(summary(d, c, r, "GB"), /^Các GPU đều vừa.*chưa nhập dung lượng RAM/); // ram: null
  assert.match(summary(d, { ...c, ram: 64 }, buildGrid(gridInput(d, { ...c, ram: 64 })), "GB"), /^Mọi thiết bị đều vừa/);
  assert.match(cellDetails(d, c, r, 1, "GB").weights.formula, /params_per_layer/);
});

test("spans compresses layer indices", () => assert.equal(spans([0, 1, 2, 5, 7, 8]), "0–2, 5, 7–8"));
