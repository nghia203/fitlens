// View 4 on configurations from data/golden: memory-llamacpp-qwen3-5-35b-a3b-q8-0-262144 (linear + full, MoE)
// and formula-gpt-oss-20b-swa-f16-32k (sliding + full).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { UiData } from "../src/fitbar.ts";
import { buildLayers, experts, gpuText, layerDetails, layersInput, NO_LAYER_WEIGHTS, rowText, summary, TITLE, totalDetails, type LayerConfig } from "../src/layers.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/memory-llamacpp-qwen3-5-35b-a3b-q8-0-262144.json");
const model = read("data/models/qwen--qwen3.5-35b-a3b.json");
const quant = read("data/quant/llama-cpp-gguf.json");
const data: UiData = {
  relErr: { value: 0.1, label: "test", source: "test" },
  models: [{ id: model.id, status: model.status, attention: model.architecture.attention, fields: model.fields }],
  hardware: [],
  quants: [{ id: "Q8_0", measured_on: quant.measured_on, entry: quant.entries.Q8_0 }],
};
const cfg: LayerConfig = { model: golden.input.model.ref, quant: "Q8_0", kv: golden.input.kv_dtype, ctx: golden.input.context_tokens, seq: golden.input.sequences };
const r = buildLayers(layersInput(data, cfg));

test("view 4 title is the question", () => assert.equal(TITLE(), "Bộ nhớ nằm ở đâu trong model?"));

test("view 4 snapshot: Qwen3.5-35B-A3B golden", () => {
  assert.equal(r.layers.map((l) => l.kind[0]).join(""), "lllf".repeat(10));
  assert.equal(r.kv.typical, golden.expected.value);
  assert.equal(r.layers.reduce((s, l) => s + l.kv.typical, 0), golden.expected.value);
  assert.equal(summary(r, "GB", false), "40 layer: 10 full (toàn cục), 30 linear");
  assert.equal(rowText(r.layers[3], "GB"), "KV 285.2 MB (256.7 – 313.7)");
  assert.equal(rowText(r.layers[3], "GiB"), "KV 272.0 MiB (244.8 – 299.2)");
  assert.match(rowText(r.layers[0], "GB"), /^hồi quy .*MB/);
  for (const l of r.layers) assert.ok(l.kv.low <= l.kv.typical && l.kv.typical <= l.kv.high);
});

test("view 4 layer detail: KV with sources; weights not divided per layer, only the labelled total", () => {
  const [kv, weights] = layerDetails(data, cfg, r, 3, "GB");
  assert.match(kv.title, /KV cache của layer 3/);
  assert.equal(kv.inputs.find((i) => i.name === "layer_types[3]")?.value, "full_attention");
  assert.ok(kv.inputs.find((i) => i.name === "head_dim")?.sources?.[0].url);
  assert.match(weights.title, /chưa có số theo layer\. Tổng cả model:/);
  assert.ok(weights.note?.startsWith(NO_LAYER_WEIGHTS()));
  const linear = layerDetails(data, cfg, r, 0, "GB");
  assert.equal(linear.length, 3);
  assert.ok(linear[1].inputs.find((i) => i.name === "linear_key_head_dim")?.sources?.length);
  assert.ok(totalDetails(data, cfg, r, "GB").weights.inputs.some((i) => i.name === "params_language"));
});

test("view 4 expert grid only from profile fields", () => {
  const e = experts(data, cfg)!;
  assert.deepEqual([e.total, e.perToken], [256, 8]);
  const { num_experts: _n, ...fields } = model.fields;
  assert.equal(experts({ ...data, models: [{ ...data.models[0], fields }] }, cfg), null);
  const { num_experts_per_tok: _k, ...noK } = model.fields;
  assert.equal(experts({ ...data, models: [{ ...data.models[0], fields: noK }] }, cfg)!.perToken, null);
});

test("view 4 missing linear_* sizes: recurrent is reported missing, not zero", () => {
  const { linear_key_head_dim: _k, ...fields } = model.fields;
  const d = { ...data, models: [{ ...data.models[0], fields }] };
  const p = buildLayers(layersInput(d, cfg));
  assert.equal(p.recurrent, null);
  assert.equal(rowText(p.layers[0], "GB"), "hồi quy chưa có");
});

test("view 4 sliding layers (gpt-oss golden shape): window caps tokens", () => {
  const g = read("data/golden/formula-gpt-oss-20b-swa-f16-32k.json");
  const model = { ...g.input.model, params_total: 1 }; // placeholder: this KV golden has no weights, none asserted
  const s = buildLayers({ model, weightBpw: 16, kvDtype: g.input.kv_dtype, contextTokens: g.input.context_tokens, sequences: 1, relErr: 0.1 });
  assert.equal(s.layers.map((l) => l.kind[0]).join(""), "sf".repeat(12));
  assert.deepEqual([s.layers[0].tokens, s.layers[1].tokens], [128, 32768]);
  assert.equal(s.kv.typical, g.expected.value);
});

test("view 4 Gemma 4: full layers show global_head_dim, KV-shared layers say they reuse KV", () => {
  const g = read("data/models/nvidia--nvidia-nemotron-3.5-bolt-e4b-bf16.json");
  const d: UiData = { ...data, models: [{ id: g.id, status: g.status, attention: g.architecture.attention, fields: g.fields }] };
  const c: LayerConfig = { ...cfg, model: g.id, ctx: 32768, seq: 1, kv: "f16" };
  const lr = buildLayers(layersInput(d, c));
  // formula-gemma4-e4b-kv-shared-f16-32k (idealised, 557842432) + llama.cpp SWA padding at n_ubatch 512:
  // the 20 sliding layers that own KV hold pad256(512 + 512) = 1024 cells, not 512: + 20 x 2048 x 512.
  assert.equal(lr.kv.typical, 557842432 + 20 * 2048 * 512);
  assert.match(layerDetails(d, c, lr, 5, "GB")[0].formula, /2 × num_key_value_heads × global_head_dim/);
  assert.match(layerDetails(d, c, lr, 0, "GB")[0].formula, /2 × num_key_value_heads × head_dim/);
  assert.match(layerDetails(d, c, lr, 30, "GB")[0].formula, /dùng lại K\/V/);
});

test("view 4 DeepSeek-V4: per-layer compressed formula, totals match formula-deepseek-v4-flash-llamacpp-f16-32k", () => {
  const g = read("data/golden/formula-deepseek-v4-flash-llamacpp-f16-32k.json");
  const m = read("data/models/deepseek-ai--deepseek-v4-flash.json");
  const d: UiData = { ...data, models: [{ id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }] };
  const c: LayerConfig = { model: m.id, quant: "Q8_0", kv: g.input.kv_dtype, ctx: g.input.context_tokens, seq: g.input.sequences };
  const res = buildLayers(layersInput(d, c));
  assert.equal(res.kv.typical, g.expected.value);
  assert.equal(summary(res, "GB", false), "43 layer: 21 nén 4 + indexer (CSA), 20 nén 128 (HCA), 2 chỉ cửa sổ trượt (không nén)");
  const [csa] = layerDetails(d, c, res, 2, "GB");
  assert.match(csa.formula, /index_head_dim/);
  assert.match(csa.formula, /compress_ratios\[2\] = 4/);
  assert.doesNotMatch(csa.formula, /2 × /);
  assert.ok(csa.inputs.find((i) => i.name === "compress_ratios[2]")?.sources?.length);
  const [swa] = layerDetails(d, c, res, 0, "GB");
  assert.match(swa.formula, /r = compress_ratios\[0\] = 0 \(0: chỉ có cửa sổ trượt\)/);
});

test("view 4 DeepSeek-V4.1: kv source layers own compressed cells, totals match formula-deepseek-v41-flash-llamacpp-f16-32k", () => {
  const g = read("data/golden/formula-deepseek-v41-flash-llamacpp-f16-32k.json");
  // No V4.1 model profile yet: fields straight from the golden input, sourced by the golden case.
  const fields = Object.fromEntries(Object.entries(g.input.model).filter(([k]) => k !== "attention")
    .map(([k, v]) => [k, { value: v, status: "provisional", sources: g.sources }]));
  const id = "deepseek-ai/DeepSeek-V4.1-Flash";
  const d: UiData = { ...data, models: [{ id, status: "provisional", attention: "compressed", fields: { ...fields, params_total: { value: 1e9, status: "provisional", sources: g.sources } } } as never] };
  const c: LayerConfig = { model: id, quant: "Q8_0", kv: g.input.kv_dtype, ctx: g.input.context_tokens, seq: g.input.sequences };
  const res = buildLayers(layersInput(d, c));
  assert.equal(res.kv.typical, g.expected.value);
  assert.equal(summary(res, "GB", false), "40 layer: 18 nén 2 (CSA, V4.1), 20 nén 1 (HCA, V4.1), 2 chỉ cửa sổ trượt (không nén)");
  const [own] = layerDetails(d, c, res, 8, "GB");
  assert.match(own.formula, /\(head_dim \+ index_head_dim\).*\(layer nguồn KV\)/);
  const [borrow] = layerDetails(d, c, res, 9, "GB");
  assert.match(borrow.formula, /đọc cache nén của layer 8/);
  assert.doesNotMatch(borrow.formula, /index_head_dim/);
});

test("view 4 nemotron_h: Mamba2 layers show their state formula, MoE layers cache nothing (formula-nemotron3-nano-30b-*)", () => {
  const g = read("data/golden/formula-nemotron3-nano-30b-recurrent-llamacpp-1seq.json");
  const { attention, ...shape } = { ...g.input.model, params_total: 1 }; // placeholder weights, none asserted
  const fields = Object.fromEntries(Object.entries(shape).map(([k, value]) => [k, { value, status: "provisional", method: "file_metadata", sources: [] }]));
  const d = { ...data, models: [{ id: "nemotron", status: "provisional", attention, fields }] } as UiData;
  const c: LayerConfig = { ...cfg, model: "nemotron", ctx: 32768, seq: 1, kv: "f16" };
  const lr = buildLayers(layersInput(d, c));
  assert.equal(lr.recurrent!.typical, 49930240); // hand value in the golden note (log: 47.62 MiB)
  assert.equal(summary(lr, "GB", false), "52 layer: 6 full (toàn cục), 23 linear, 23 MoE/MLP (không cache)");
  assert.equal(rowText(lr.layers[1], "GB"), "không cache");
  const [kv, rec] = layerDetails(d, c, lr, 0, "GB");
  assert.match(kv.formula, /layer mamba không giữ K\/V/);
  assert.match(rec.formula, /mamba_num_heads × mamba_head_dim/);
  assert.match(layerDetails(d, c, lr, 1, "GB")[0].formula, /MoE\/MLP/);
});

test("view 4 -ub control: Gemma-4-31B at -ub 1024 reproduces the real llama.cpp log (#21690), the default 512 does not", () => {
  const g = read("data/golden/formula-gemma4-31b-swa-llamacpp-ub1024-q4-0-128k.json");
  const m = read("data/models/google--gemma-4-31b-it.json");
  const d: UiData = { ...data, models: [{ id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }] };
  const c: LayerConfig = { model: m.id, quant: "Q8_0", kv: g.input.kv_dtype, ctx: g.input.context_tokens, seq: g.input.sequences };
  assert.equal(buildLayers(layersInput(d, { ...c, ub: 1024 })).kv.typical, g.expected.value);
  assert.ok(buildLayers(layersInput(d, c)).kv.typical < g.expected.value); // default 512: SWA window 1536 cells, not 2048
  const sliding = layerDetails(d, { ...c, ub: 1024 }, buildLayers(layersInput(d, { ...c, ub: 1024 })), 0, "GB")[0];
  assert.match(sliding.formula, /n_ubatch 1024/);
});

test("view 4 --swa-full control: sliding layers keep the whole context (golden formula-gpt-oss-20b-swa-full)", () => {
  const g = read("data/golden/formula-gpt-oss-20b-swa-full-llamacpp-ub512-f16-4k.json");
  const m = read("data/models/openai--gpt-oss-20b.json");
  const d: UiData = { ...data, models: [{ id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }] };
  const c: LayerConfig = { model: m.id, quant: "Q8_0", kv: g.input.kv_dtype, ctx: g.input.context_tokens, seq: g.input.sequences, swa: true };
  const lr = buildLayers(layersInput(d, c));
  assert.equal(lr.kv.typical, g.expected.value);
  assert.ok(buildLayers(layersInput(d, { ...c, swa: false })).kv.typical < g.expected.value);
  assert.match(layerDetails(d, c, lr, 0, "GB")[0].formula, /--swa-full/);
});

test("view 4 --no-kv-unified control: one KV stream per sequence (golden formula-gpt-oss-20b ... x4-no-kv-unified)", () => {
  const g = read("data/golden/formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k-x4-no-kv-unified.json");
  const m = read("data/models/openai--gpt-oss-20b.json");
  const d: UiData = { ...data, models: [{ id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }] };
  const c: LayerConfig = { model: m.id, quant: "Q8_0", kv: g.input.kv_dtype, ctx: g.input.context_tokens, seq: g.input.sequences, nku: true };
  const lr = buildLayers(layersInput(d, c));
  assert.equal(lr.kv.typical, g.expected.value);
  assert.ok(buildLayers(layersInput(d, { ...c, nku: false })).kv.typical < g.expected.value);
  assert.match(layerDetails(d, c, lr, 0, "GB")[0].formula, /--no-kv-unified/);
});

test("view 4 on several GPUs: llama.cpp's even layer split, each GPU with its layers' KV and state", () => {
  assert.equal(r.gpus, null);
  // -ngl 999 on n GPUs: layer il → GPU upper_bound(splits, il / (n_layer + 1)); 40 layers, the output layer is the 41st.
  const two = buildLayers(layersInput(data, cfg, 2)), three = buildLayers(layersInput(data, cfg, 3));
  const range = (xs: number[]) => `${xs[0]}–${xs[xs.length - 1]}`;
  assert.deepEqual(two.gpus!.map((g) => range(g.layers)), ["0–20", "21–39"]);
  assert.deepEqual(three.gpus!.map((g) => range(g.layers)), ["0–13", "14–27", "28–39"]);
  // Full layers are every 4th (3, 7, …): five on each of two GPUs, so the KV halves; the state follows the linear layers (16 and 14).
  assert.equal(two.gpus![0].kv.typical, r.kv.typical / 2);
  assert.equal(two.gpus![0].kv.typical + two.gpus![1].kv.typical, r.kv.typical);
  const lin = r.layers.find((l) => l.kind === "linear")!.recurrent!.typical;
  assert.deepEqual(two.gpus!.map((g) => g.recurrent!.typical), [16 * lin, 14 * lin]);
  assert.deepEqual(gpuText(two, "GB"), ["GPU 0 · layer 0–20 · KV 1.4 GB (1.3 – 1.6) · trạng thái hồi quy 35.1 MB (31.6 – 38.6)",
    "GPU 1 · layer 21–39 · KV 1.4 GB (1.3 – 1.6) · trạng thái hồi quy 30.7 MB (27.7 – 33.8)"]);
  // More GPUs than layers: the empty ones are not listed.
  const tiny = buildLayers({ ...layersInput(data, cfg, 8), model: { ...layersInput(data, cfg).model, num_hidden_layers: 4, layer_types: ["linear_attention", "linear_attention", "linear_attention", "full_attention"] } });
  assert.ok(tiny.gpus!.length <= 4 && tiny.gpus!.every((g) => g.layers.length === 1), JSON.stringify(tiny.gpus!.map((g) => g.layers)));
});
