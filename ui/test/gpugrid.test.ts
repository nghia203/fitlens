// View 5 on the configuration of data/golden/formula-split-layer-kv-{cpu,gpu0}.json (-ngl 8 -ts 1,3, 10-layer GQA),
// plus a real profile (qwen3.5-35b-a3b, linear + full layers) for the recurrent state.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { UiData } from "../src/fitbar.ts";
import { buildGrid, cellDetails, cellText, fitGpus, fitMix, gridInput, stackOf, NO_DEVICE_WEIGHTS, spans, summary, TITLE, type GridConfig } from "../src/gpugrid.ts";
import { fitMemory } from "../../engine/src/fit.ts";
import { buildView, fitInput, gpuCount } from "../src/fitbar.ts";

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

test("view 5 title is the question", () => assert.equal(TITLE(), "Chia nhiều GPU hoặc offload thế nào?"));

test("view 5 snapshot: split-layer goldens", () => {
  assert.deepEqual(g.cells.map((c) => c.device), ["cpu", 0, 1]);
  assert.equal(g.cells[0].kv.typical, cpu.expected.value);
  assert.equal(g.cells[1].kv.typical, gpu0.expected.value);
  const t = g.cells.map((c) => cellText(data, cfg, c, "GB"));
  assert.deepEqual(t.map((x) => x.layers), ["3 layer (0–2)", "2 layer (3–4)", "5 layer (5–9) + layer output"]);
  assert.equal(t[1].name, `GPU 0: ${rtx.name} (chưa xác minh)`); // rtx-5090 record is provisional
  assert.equal(t[1].kv, "1.0 MB (921.6 kB – 1.1 MB)");
  assert.equal(t[0].capacity, "chưa nhập");
  assert.deepEqual(g.cells.map((c) => c.verdict), ["no_capacity", "open", "open"]);
  assert.equal(t[1].weights, "chưa có theo thiết bị");
  assert.match(summary(data, cfg, g, "GB"), /^KV không làm tràn thiết bị nào.*chưa xác minh$/);
});

test("view 5 details: split formula with llama.cpp source, weights not divided", () => {
  const d = cellDetails(data, cfg, g, 1, "GB");
  assert.ok(d.layers.inputs.some((i) => i.sources?.[0].url.includes("llama-model.cpp")));
  assert.equal(d.layers.inputs.find((i) => i.name === "tensor_split (-ts)")?.value, "1, 3");
  assert.ok(d.weights.note?.startsWith(NO_DEVICE_WEIGHTS()));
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
  assert.match(summary(d, c, r, "GB"), /^Các GPU đều vừa; chưa nhập RAM/); // ram: null
  assert.match(summary(d, { ...c, ram: 64 }, buildGrid(gridInput(d, { ...c, ram: 64 })), "GB"), /^Mọi thiết bị đều vừa/);
  assert.match(cellDetails(d, c, r, 1, "GB").weights.formula, /params_per_layer/);
});

// The fit view on ngpu identical GPUs (fitGpus): totals as one GPU, capacity × ngpu, verdict also per GPU.
test("fit on identical GPUs: one GPU is the single-GPU fit; more add capacity, not memory", () => {
  const model = read("data/models/qwen--qwen3.5-35b-a3b.json");
  const d: UiData = { ...data, models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }] };
  const c = { model: model.id, hw: rtx.id, quant: "Q8_0", kv: "f16" as const, ctx: 4096, seq: 1 };
  const one = fitGpus(d, c);
  assert.deepEqual(one, { fit: fitMemory(fitInput(d, c)), n: 1, cells: null });
  const two = fitGpus(d, { ...c, ngpu: 2 });
  assert.equal(two.n, 2);
  assert.equal(two.fit.capacityBytes, 2 * one.fit.capacityBytes);
  assert.deepEqual(two.fit.used, one.fit.used);
  assert.equal(two.fit.free.typical, two.fit.capacityBytes - two.fit.used.typical);
  assert.deepEqual(two.cells!.map((x) => x.device), [0, 1]); // the CPU (input embedding) is not a GPU
  assert.ok(Math.abs(two.cells!.reduce((a, x) => a + x.known.typical, 0) - one.fit.used.typical) < 1, "the GPUs hold what one GPU would");
  assert.match(buildView(d, { ...c, ngpu: 2 }, two.fit, "GB").details.free.formula, /^capacity = ngpu × memory_gb/);
});

test("fit on identical GPUs: the fullest GPU decides even when the total fits", () => {
  const model = read("data/models/qwen--qwen3.5-35b-a3b.json");
  const mk = (gb: number): UiData => ({ ...data, models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }],
    hardware: [{ ...rtx, fields: { ...rtx.fields, memory_gb: { ...rtx.fields.memory_gb, value: gb } } }] });
  const c = { model: model.id, hw: rtx.id, quant: "Q8_0", kv: "f16" as const, ctx: 4096, seq: 1, ngpu: 4 };
  const cells = fitGpus(mk(1000), c).cells!;
  // 40 layers + output over 4 GPUs: llama.cpp's float split points give GPU 0 eleven layers, so it holds the most.
  assert.deepEqual(cells.map((x) => x.layers.length), [11, 10, 10, 9]);
  const most = Math.max(...cells.map((x) => x.known.high)), even = cells.reduce((a, x) => a + x.known.high, 0) / 4;
  const g = fitGpus(mk((most + even) / 2 / 1e9), c); // each GPU gets a little more than an even share, less than GPU 0 needs
  assert.ok(g.fit.used.high <= g.fit.capacityBytes, "the total fits");
  assert.notEqual(g.fit.verdict, "fits");
  assert.notEqual(g.cells![0].verdict, "fits");
});

test("fit on identical GPUs: unified memory is one device; no per-layer weights leaves the total to decide", () => {
  const mac = read("data/hardware/apple-m4-max.json");
  const d: UiData = { ...data, hardware: [rtx, mac] };
  assert.equal(gpuCount(d, { ...cfg, hw: mac.id, ngpu: 2 }), 1);
  assert.equal(gpuCount(d, { ...cfg, hw: rtx.id, ngpu: 99 }), 8);
  assert.equal(gpuCount(d, { ...cfg, hw: rtx.id, ngpu: 0 }), 1);
  const c = { model: "synthetic", hw: rtx.id, quant: "Q8_0", kv: cpu.input.kv_dtype, ctx: cpu.input.context_tokens, seq: 1, ngpu: 2 };
  const g = fitGpus(d, c); // the synthetic profile has no params_per_layer
  assert.ok(g.cells!.every((x) => x.verdict === "open"));
  assert.equal(g.fit.verdict, g.fit.used.high <= g.fit.capacityBytes ? "fits" : "tight");
});

test("fit on a mix of cards: each GPU against its own memory, capacity the sum", () => {
  const model = read("data/models/qwen--qwen3.5-35b-a3b.json"), r3090 = read("data/hardware/nvidia-rtx-3090.json"), r4060 = read("data/hardware/nvidia-rtx-4060-ti-16gb.json");
  const d: UiData = { ...data, models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }], hardware: [rtx, r3090, r4060] };
  const c = { model: model.id, hw: rtx.id, quant: "Q8_0", kv: "f16" as const, ctx: 4096, seq: 1 };
  // Identical cards are the count.
  assert.deepEqual(fitMix(d, c, [rtx.id, rtx.id]), fitGpus(d, { ...c, ngpu: 2 }));
  const m = fitMix(d, c, [r3090.id, r4060.id]);
  const cap = (h: typeof rtx) => fitMemory(fitInput(d, { ...c, hw: h.id })).capacityBytes;
  assert.equal(m.n, 2);
  assert.equal(m.fit.capacityBytes, cap(r3090) + cap(r4060));
  assert.deepEqual(m.cells!.map((x) => x.capacity), [cap(r3090), cap(r4060)]);
  // llama.cpp's default split follows memory: the 24 GB card takes more layers than the 16 GB one.
  assert.ok(m.cells![0].layers.length > m.cells![1].layers.length);
  assert.deepEqual(m.fit.used, fitGpus(d, c).fit.used);
});

test("spans compresses layer indices", () => assert.equal(spans([0, 1, 2, 5, 7, 8]), "0–2, 5, 7–8"));

test("the grid's GPUs as a count: identical cards stack, a mix is its first card", () => {
  assert.deepEqual(stackOf(["a", "a", "a"]), { hw: "a", ngpu: 3 });
  assert.deepEqual(stackOf(["a"]), { hw: "a", ngpu: 1 });
  assert.deepEqual(stackOf(["b", "a", "a"]), { hw: "b", ngpu: 1 });
});
