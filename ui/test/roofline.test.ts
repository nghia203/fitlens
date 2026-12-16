// View 7 on configurations from data/golden: formula-decode-overhead-fit (synthetic Llama-2-7B, F16, 400 GB/s,
// a = 1.1, b_s = 0.005) and speed-m4-max-32c-llama2-7b-q4-0-tg (model and hardware read from disk; Llama-2-7B is
// deprecated, so not in the UI list).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { DecodeFitRec, UiData } from "../src/fitbar.ts";
import { buildRoofline, caveats, findFit, NO_FIT, rooflineDetails, rooflineInput, summary, TITLE, type RooflineConfig } from "../src/roofline.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const golden = read("data/golden/formula-decode-overhead-fit.json");
const speed = read("data/golden/speed-m4-max-32c-llama2-7b-q4-0-tg.json");
const llama = read("data/models/nousresearch--llama-2-7b-hf.json");
const m4 = read("data/hardware/apple-m4-max-32c.json");

const gi = golden.input;
const v = (value: unknown) => ({ value, method: "test", status: "verified" });
const fit: DecodeFitRec = {
  runtime: "llama.cpp", versions: ["b1550"], vendor: "apple", hardware_kind: "apple_silicon", quant: "F16", ...gi.decode_fit, samples: 25,
  bandwidth_gbs: [100, 819], models: [llama.id], batches: [1], gen_tokens: [128], status: "provisional", sources: golden.sources,
};
const data: UiData = {
  relErr: { value: 0, label: "test", source: "test" },
  speedRelErr: { value: 0.12, label: "test", source: "test" },
  models: [
    { id: "golden", status: "verified", attention: gi.model.attention,
      fields: { ...Object.fromEntries(Object.entries(gi.model).filter(([k]) => k !== "attention").map(([k, x]) => [k, v(x)])), max_context: v(4096) } },
    { id: llama.id, status: llama.status, attention: llama.architecture.attention, fields: llama.fields },
  ],
  hardware: [
    { id: "bw400", name: "bw400", vendor: "apple", kind: "apple_silicon", status: "verified", fields: { memory_gb: v(64), memory_bandwidth_gbs: v(gi.bandwidth_gbs) } },
    { id: m4.id, name: m4.name, vendor: m4.vendor, kind: m4.kind, status: m4.status, fields: m4.fields },
  ],
  quants: [{ id: "F16", entry: { ...v(gi.weight_bpw), unit: "bpw" } }, { id: "Q4_0", entry: { ...v(4.5), unit: "bpw" } }],
  decodeFits: [fit],
};

test("view 7 title is the question", () => assert.equal(TITLE(), "Nhanh tới đâu, nghẽn ở đâu?"));

test("view 7 snapshot: formula-decode-overhead-fit at 64 tokens", () => {
  const c: RooflineConfig = { model: "golden", hw: "bw400", quant: "F16", ctx: gi.context_tokens };
  const r = buildRoofline(rooflineInput(data, c));
  assert.ok(Math.abs(r.predicted!.typical - golden.expected.value) / golden.expected.value < 1e-9);
  assert.equal(r.predicted!.typical.toFixed(4), "23.7179");
  assert.ok(Math.abs(r.predicted!.low - golden.expected.value * 0.88) < 1e-9);
  assert.equal(r.upper.typical.toFixed(4), (400e9 / 13513554432).toFixed(4));
  assert.equal(r.kv.typical, 33554432);
  // seconds/token = a × weights/BW + a × kv/BW + b_s, and the parts add back to 1 / predicted.
  const total = r.split.weights.typical + r.split.kv.typical + r.split.overhead.typical;
  assert.ok(Math.abs(1 / total - r.predicted!.typical) < 1e-9);
  assert.equal(r.bottleneck, "weights");
  assert.equal(r.split.overhead.typical, 0.005);
  // Longer context reads more KV: both curves fall.
  assert.ok(r.points.at(-1)!.predicted!.typical < r.points[0].predicted!.typical);
  assert.match(summary(data, c, r), /^≈ 23\.7 token\/s \(20\.9 – 26\.6\), nghẽn ở đọc trọng số \(\d+%\) — dùng dữ liệu chưa xác minh$/);
  const cv = caveats(data, c);
  assert.match(cv[0], /đo trên NousResearch\/Llama-2-7b-hf, batch 1, llama-bench tg128/);
  assert.ok(cv.some((x) => x.startsWith("Model đang chọn không nằm trong số đo")));
  const d = rooflineDetails(data, c, r, "GB");
  assert.ok(d.predicted.inputs.find((i) => i.name === "a")!.sources!.length);
  assert.ok(d.upper.inputs.find((i) => i.name === "memory_bandwidth_gbs"));
});

test("view 7 Llama-2-7B Q4_0 on M4 Max 32c (speed golden case): no fit for Q4_0 here means ceiling only", () => {
  const c: RooflineConfig = { model: llama.id, hw: m4.id, quant: "Q4_0", ctx: speed.input.context_tokens };
  const r = buildRoofline(rooflineInput(data, c));
  assert.equal(r.predicted, null);
  assert.equal(r.split.overhead.typical, 0);
  assert.ok(r.upper.typical > speed.expected.value); // the measured speed stays under the ceiling
  assert.match(summary(data, c, r), /^Tối đa .* thực tế chậm hơn; nghẽn ở/);
  assert.ok(caveats(data, c)[0].startsWith(NO_FIT()));
  // The same case with the F16 fit present and the model in the fit: not flagged as another model.
  const cv = caveats(data, { ...c, quant: "F16" });
  assert.ok(!cv.some((x) => x.startsWith("Model đang chọn không nằm")));
});

test("view 7: a fit of another vendor with the same kind is not used", () => {
  const gpu = (id: string, vendor: string) => ({ id, name: id, vendor, kind: "discrete_gpu", status: "verified", fields: { memory_gb: v(24), memory_bandwidth_gbs: v(960) } });
  const d: UiData = { ...data, hardware: [gpu("nv", "nvidia"), gpu("rx", "amd")], decodeFits: [{ ...fit, vendor: "nvidia", hardware_kind: "discrete_gpu", quant: "Q4_0" }] };
  assert.equal(findFit(d, { model: llama.id, hw: "nv", quant: "Q4_0", ctx: 64 })?.vendor, "nvidia");
  assert.equal(findFit(d, { model: llama.id, hw: "rx", quant: "Q4_0", ctx: 64 }), null);
});

test("view 7 reads the --swa-full and --no-kv-unified KV (golden formula-gpt-oss-20b-swa-full ...)", () => {
  const g = read("data/golden/formula-gpt-oss-20b-swa-full-llamacpp-ub512-f16-4k.json");
  const gm = g.input.model;
  const d: UiData = { ...data, models: [{ id: "gpt-oss", status: "verified", attention: gm.attention,
    fields: { ...Object.fromEntries(Object.entries(gm).filter(([k]) => k !== "attention").map(([k, x]) => [k, v(x)])), max_context: v(131072), params_total: v(21e9), params_active: v(3.6e9) } }] };
  const c: RooflineConfig = { model: "gpt-oss", hw: "bw400", quant: "F16", ctx: g.input.context_tokens };
  const ideal = buildRoofline(rooflineInput(d, c)).kv.typical;
  assert.equal(buildRoofline(rooflineInput(d, { ...c, swa: true })).kv.typical, g.expected.value);
  assert.ok(ideal < g.expected.value); // llama.cpp default -ub 512 still pads the sliding window to 768 cells
  assert.ok(buildRoofline(rooflineInput(d, { ...c, ctx: 4000, nku: true })).kv.typical > buildRoofline(rooflineInput(d, { ...c, ctx: 4000 })).kv.typical); // pad256(4000) = 4096
});
