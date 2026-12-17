// View 8 on configurations from data/golden: speed-m4-max-32c-llama2-7b-q4-0-tg (Llama-2-7B on M4 Max 32c, Q4_0, 64 tokens)
// pinned, against Q8_0 and F16 on the same hardware and against RTX 5090. Model, hardware and quant read from disk;
// the Q4_0 fit uses the a / b_s of formula-decode-overhead-fit so the prediction path is exercised.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { buildCurve } from "../src/curve.ts";
import { buildView, fitInput, gpuCount, type UiData } from "../src/fitbar.ts";
import { buildRoofline, rooflineInput } from "../src/roofline.ts";
import {
  addConfig, asConfig, buildColumn, configParams, diffKeys, fmtDelta, parseConfigs, rows, sharedScale, TITLE, type CompareConfig,
} from "../src/compare.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const speed = read("data/golden/speed-m4-max-32c-llama2-7b-q4-0-tg.json");
const overhead = read("data/golden/formula-decode-overhead-fit.json");
const llama = read("data/models/nousresearch--llama-2-7b-hf.json");
const quant = read("data/quant/llama-cpp-gguf.json");
const hw = ["apple-m4-max-32c", "nvidia-rtx-5090"].map((id) => read(`data/hardware/${id}.json`));
const data: UiData = {
  relErr: { value: 0.07, label: "test", source: "test" },
  speedRelErr: { value: 0.12, label: "test", source: "test" },
  models: [{ id: llama.id, status: llama.status, attention: llama.architecture.attention, fields: llama.fields }],
  hardware: hw.map((h) => ({ id: h.id, name: h.name, vendor: h.vendor, kind: h.kind, status: h.status, fields: h.fields })),
  quants: ["Q4_0", "Q8_0", "F16"].map((id) => ({ id, measured_on: quant.measured_on, entry: quant.entries[id] })),
  decodeFits: [{ runtime: "llama.cpp", versions: ["b1550"], vendor: "apple", hardware_kind: "apple_silicon", quant: "Q4_0", ...overhead.input.decode_fit, samples: 25,
    bandwidth_gbs: [100, 819], models: [llama.id], batches: [1], gen_tokens: [128], status: "provisional", sources: overhead.sources }],
};
const pinned: CompareConfig = { model: llama.id, hw: speed.input.hardware_id, quant: speed.input.quant, ctx: speed.input.context_tokens, ngpu: 1 };
const col = (c: CompareConfig) => {
  const curve = buildCurve(fitInput(data, asConfig(c)), llama.fields.max_context.value, gpuCount(data, c));
  return buildColumn(data, c, curve, buildRoofline(rooflineInput(data, c)), "GB");
};

test("view 8 title is the question", () => assert.equal(TITLE(), "Chọn cấu hình nào?"));

test("view 8: add copies the pinned config, at most 3; diff marks only the changed key; URL round-trips", () => {
  let cs = addConfig([pinned], 0);
  assert.deepEqual(cs[1], pinned);
  cs[1].quant = "Q8_0";
  cs = addConfig(cs, 0);
  cs[2].hw = "nvidia-rtx-5090";
  assert.equal(addConfig(cs, 0).length, 3);
  assert.deepEqual(diffKeys(cs[1], cs[0]), ["quant"]);
  assert.deepEqual(diffKeys(cs[2], cs[0]), ["hw"]);
  assert.deepEqual(parseConfigs(new URLSearchParams(configParams(cs, 1)), data), { configs: cs, pin: 1 });
  // Unknown ids fall back to the first record; a bad pin to 0.
  assert.deepEqual(parseConfigs(new URLSearchParams("c=x,y,z,0&pin=7"), data).configs[0], { model: llama.id, hw: hw[0].id, quant: "Q4_0", ctx: 4096, ngpu: 1 });
});

test("view 8: a column's GPU count rides in the URL only above 1, and unified memory is one device", () => {
  const two = { ...pinned, hw: "nvidia-rtx-5090", ngpu: 2 };
  assert.deepEqual(configParams([pinned, two], 0)[1], ["c", `${llama.id},nvidia-rtx-5090,${pinned.quant},${pinned.ctx},2`]);
  assert.deepEqual(configParams([pinned], 0)[0], ["c", `${llama.id},${pinned.hw},${pinned.quant},${pinned.ctx}`]);
  assert.deepEqual(parseConfigs(new URLSearchParams(configParams([pinned, two], 1)), data), { configs: [pinned, two], pin: 1 });
  assert.equal(parseConfigs(new URLSearchParams(`c=${llama.id},${pinned.hw},Q4_0,4096,4`), data).configs[0].ngpu, 1); // M4 Max: unified
  assert.equal(parseConfigs(new URLSearchParams(`c=${llama.id},nvidia-rtx-5090,Q4_0,4096,99`), data).configs[0].ngpu, 8);
  assert.equal(parseConfigs(new URLSearchParams(`c=${llama.id},nvidia-rtx-5090,Q4_0,4096,x`), data).configs[0].ngpu, 1);
  assert.deepEqual(diffKeys(two, { ...two, ngpu: 1 }), ["ngpu"]);
});

test("view 8: a column on two cards has twice the capacity, the same sums and speed, a max context at least as long", () => {
  const one = col({ ...pinned, hw: "nvidia-rtx-5090", quant: "F16", ctx: 4096 }), two = col({ ...one.config, ngpu: 2 });
  assert.equal(two.view.capacity, 2 * one.view.capacity);
  assert.deepEqual(two.view.band, one.view.band);
  assert.deepEqual(two.roof, one.roof);
  assert.ok((two.max.typical ?? 0) >= (one.max.typical ?? 0));
  assert.match(two.details["speed.upper"].note ?? "", /2 GPU/);
  assert.match(two.details.maxctx.formula, /2 GPU/);
  assert.equal(one.details["speed.upper"].note, col({ ...one.config }).details["speed.upper"].note);
});

test("view 8: deltas", () => {
  assert.equal(fmtDelta(10.2e9, 7e9, "bytes", "GB"), "+3.2 GB");
  assert.equal(fmtDelta(82, 100, "pct", "GB"), "−18%");
  assert.equal(fmtDelta(1, 1, "pct", "GB"), "±0%");
  assert.equal(fmtDelta(null, 1, "pct", "GB"), "");
});

test("view 8 snapshot: Q4_0 pinned vs Q8_0 vs F16 on M4 Max 32c, and RTX 5090", () => {
  const [a, b, c, d] = [pinned, { ...pinned, quant: "Q8_0" }, { ...pinned, quant: "F16" }, { ...pinned, hw: "nvidia-rtx-5090" }].map(col);
  // Same numbers as views 1, 2 and 7 compute on their own.
  const v1 = buildView(data, asConfig(pinned), buildCurve(fitInput(data, asConfig(pinned)), 4096).at, "GB");
  assert.deepEqual(a.view.band, v1.band);
  assert.deepEqual(a.roof.upper, buildRoofline(rooflineInput(data, pinned)).upper);
  // Prediction only where a fit exists (apple_silicon + Q4_0); the pinned one is under its ceiling and the measured speed under the ceiling.
  assert.ok(a.roof.predicted && a.roof.predicted.typical < a.roof.upper.typical);
  assert.ok(a.roof.upper.typical > speed.expected.value);
  assert.equal(b.roof.predicted, null);
  assert.equal(d.roof.predicted, null);
  // More bits per weight: more memory, lower ceiling. Everything fits a 7B model at 64 tokens; max context is the model's.
  assert.ok(a.view.band.typical < b.view.band.typical && b.view.band.typical < c.view.band.typical);
  assert.ok(a.roof.upper.typical > b.roof.upper.typical && b.roof.upper.typical > c.roof.upper.typical);
  for (const x of [a, b, c, d]) { assert.equal(x.max.capped, true); assert.equal(x.maxText.verdict, "fits"); }
  // Shared scale = the largest of all columns.
  const s = sharedScale([a, b, c, d]);
  assert.equal(s.bytes, Math.max(a.view.scaleMax, b.view.scaleMax, c.view.scaleMax, d.view.scaleMax));
  assert.ok(s.tps >= d.roof.upper.high && s.tps >= a.roof.predicted!.high);
  // Rows: no delta on the pinned column; the F16 column shows bytes as "+x GB" and speed as "−y%".
  assert.ok(rows(a, a, "GB", true).every((r) => r.delta === ""));
  const rc = rows(c, a, "GB", false);
  assert.match(rc.find((r) => r.label === "Tổng dùng")!.delta, /^\+\d+\.\d GB$/);
  assert.match(rc.find((r) => r.label.startsWith("Trần"))!.delta, /^−\d+%$/);
  assert.equal(rc.find((r) => r.label === "Context tối đa")!.delta, "±0%");
  assert.equal(rc.find((r) => r.key === "speed.predicted")!.delta, ""); // nothing to compare: F16 has no fit here
  // Provisional inputs (Llama max_context) carry the "chưa xác minh" flag.
  assert.equal(a.unverified, true);
  assert.ok(a.details["speed.predicted"].inputs.some((i) => i.name === "a" && i.sources?.length));
  assert.ok(a.details.maxctx.inputs.some((i) => i.name === "max_context" && i.status === "provisional"));
});
