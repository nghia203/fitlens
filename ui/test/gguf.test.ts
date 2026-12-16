// GGUF header reader: synthetic files written here byte by byte (format of ggml/include/gguf.h), checked against tensor sizes
// worked out by hand from the ggml block sizes, and against the engine through fitMemory.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type ModelRec, type UiData } from "../src/fitbar.ts";
import { GgufError, localModel, matchProfiles, NeedMore, parseGguf, readHeaders, tensorBytes, type Gguf } from "../src/gguf.ts";

type V = { t: "u32" | "u64" | "f32" | "str" | "bool"; v: number | string | boolean } | { t: "arr"; et: "u32" | "str" | "i32"; v: (number | string)[] };
function gguf(meta: Record<string, V>, tensors: { name: string; ne: number[]; type: number }[], version = 3): Uint8Array {
  const out: number[] = [];
  const u8 = (n: number) => out.push(n & 255);
  const u32 = (n: number) => { const b = new DataView(new ArrayBuffer(4)); b.setUint32(0, n, true); out.push(...new Uint8Array(b.buffer)); };
  const i32 = u32;
  const u64 = (n: number) => { const b = new DataView(new ArrayBuffer(8)); b.setBigUint64(0, BigInt(n), true); out.push(...new Uint8Array(b.buffer)); };
  const str = (s: string) => { const e = new TextEncoder().encode(s); u64(e.length); out.push(...e); };
  const TYPE = { u32: 4, i32: 5, f32: 6, bool: 7, str: 8, u64: 10 } as const;
  const val = (t: keyof typeof TYPE, v: number | string | boolean) => {
    if (t === "u32" || t === "i32") u32(v as number); else if (t === "u64") u64(v as number); else if (t === "str") str(v as string); else if (t === "bool") u8(v ? 1 : 0);
    else { const b = new DataView(new ArrayBuffer(4)); b.setFloat32(0, v as number, true); out.push(...new Uint8Array(b.buffer)); }
  };
  out.push(...new TextEncoder().encode("GGUF")); u32(version); u64(tensors.length); u64(Object.keys(meta).length);
  for (const [k, x] of Object.entries(meta)) {
    str(k);
    if (x.t === "arr") { i32(9); i32(TYPE[x.et]); u64(x.v.length); for (const e of x.v) val(x.et, e); }
    else { i32(TYPE[x.t]); val(x.t, x.v); }
  }
  let off = 0;
  for (const x of tensors) { str(x.name); u32(x.ne.length); for (const n of x.ne) u64(n); i32(x.type); u64(off); off += 1024; }
  return new Uint8Array(out);
}

const F16 = 1, Q8_0 = 8, Q4_K = 12, Q6_K = 14;
const qwen3 = (extra: Record<string, V> = {}, tensors?: { name: string; ne: number[]; type: number }[]) => gguf({
  "general.architecture": { t: "str", v: "qwen3" }, "general.name": { t: "str", v: "Tiny Qwen3" },
  "qwen3.block_count": { t: "u32", v: 2 }, "qwen3.context_length": { t: "u32", v: 4096 }, "qwen3.embedding_length": { t: "u32", v: 256 },
  "qwen3.attention.head_count": { t: "u32", v: 8 }, "qwen3.attention.head_count_kv": { t: "u32", v: 2 }, "qwen3.attention.key_length": { t: "u32", v: 64 },
  "qwen3.attention.value_length": { t: "u32", v: 64 }, "tokenizer.ggml.tokens": { t: "arr", et: "str", v: ["a", "b", "c"] },
  "tokenizer.ggml.token_type": { t: "arr", et: "i32", v: Array(5000).fill(1) }, ...extra,
}, tensors ?? [
  { name: "token_embd.weight", ne: [256, 1000], type: F16 },
  { name: "blk.0.attn_q.weight", ne: [256, 512], type: Q8_0 }, { name: "blk.0.ffn_up.weight", ne: [256, 768], type: Q4_K },
  { name: "blk.1.attn_q.weight", ne: [256, 512], type: Q8_0 }, { name: "blk.1.ffn_up.weight", ne: [256, 768], type: Q6_K },
  { name: "output_norm.weight", ne: [256], type: 0 }, { name: "output.weight", ne: [256, 1000], type: Q6_K },
]);

test("tensor sizes follow the ggml block tables", () => {
  assert.equal(tensorBytes({ name: "x", ne: [256, 1000], type: F16 }), 256 * 1000 * 2);
  assert.equal(tensorBytes({ name: "x", ne: [256, 512], type: Q8_0 }), (256 * 512 / 32) * 34);
  assert.equal(tensorBytes({ name: "x", ne: [256, 768], type: Q4_K }), (256 * 768 / 256) * 144);
  assert.equal(tensorBytes({ name: "x", ne: [256, 768], type: Q6_K }), (256 * 768 / 256) * 210);
  assert.throws(() => tensorBytes({ name: "x", ne: [100], type: Q4_K }), GgufError);
  assert.throws(() => tensorBytes({ name: "x", ne: [32], type: 31 }), GgufError); // removed Q4_0_4_4
});

test("header: metadata, string arrays kept, large numeric arrays skipped, tensor infos", () => {
  const g = parseGguf(qwen3());
  assert.equal(g.version, 3);
  assert.equal(g.meta["qwen3.block_count"], 2);
  assert.deepEqual(g.meta["tokenizer.ggml.tokens"], ["a", "b", "c"]);
  assert.deepEqual(g.meta["tokenizer.ggml.token_type"], []);
  assert.equal(g.tensors.length, 7);
  assert.deepEqual(g.tensors[1], { name: "blk.0.attn_q.weight", ne: [256, 512], type: Q8_0 });
});

test("a cut header asks for more bytes; a wrong magic or version is refused", () => {
  const full = qwen3();
  assert.throws(() => parseGguf(full.slice(0, 200)), (e) => e instanceof NeedMore && e.need > 200);
  assert.throws(() => parseGguf(new TextEncoder().encode("GGML0000")), GgufError);
  assert.throws(() => parseGguf(qwen3().map((b, i) => (i === 4 ? 9 : b))), GgufError);
});

test("readHeaders grows the slice until the header parses", async () => {
  const bytes = qwen3();
  let reads = 0;
  const file = { name: "tiny.gguf", size: bytes.length, slice: (a: number, b: number) => ({ arrayBuffer: async () => { reads++; return bytes.slice(a, b).buffer; } }) };
  const [g] = await readHeaders([file]);
  assert.equal(g.tensors.length, 7);
  assert.equal(reads, 1); // the 8 MB first slice covers a small file
});

const empty: UiData = { relErr: { value: 0, label: "t", source: "t" }, models: [], hardware: [], quants: [] };
const hw = { id: "card", name: "card", status: "verified", fields: { memory_gb: { value: 1, method: "t", status: "verified" } } };

test("plain full-attention file: KV shape from the header, weights byte for byte through fitMemory", () => {
  const g = parseGguf(qwen3());
  const lm = localModel("tiny-Q4_K_M.gguf", [g], []);
  const f = (k: string) => lm.model.fields[k]?.value;
  assert.equal(lm.model.attention, "gqa");
  assert.equal(f("num_hidden_layers"), 2); assert.equal(f("num_key_value_heads"), 2); assert.equal(f("head_dim"), 64); assert.equal(f("max_context"), 4096);
  assert.equal(f("tie_word_embeddings"), false);
  const bytes = g.tensors.reduce((a, x) => a + tensorBytes(x), 0);
  assert.equal(lm.summary.bytes, bytes);
  const d: UiData = { ...empty, models: [lm.model], hardware: [hw], quants: [lm.quant] };
  const r = fitMemory(fitInput(d, { model: lm.model.id, hw: "card", quant: lm.quant.id, kv: "f16", ctx: 1000, seq: 1 }));
  // GPU: both layers + output (+ output_norm); token_embd stays on the CPU (llama.cpp input layer)
  const gpu = bytes - 256 * 1000 * 2;
  assert.ok(Math.abs(r.weights.typical - gpu) < 8, `${r.weights.typical} vs ${gpu}`); // rounding each group to whole parameters
  assert.ok(Math.abs(r.cpuWeights!.typical - 256 * 1000 * 2) < 8);
  assert.equal(r.kv.typical, 2 * 2 * 2 * 64 * 2 * 1000); // layers × K,V × kv heads × head_dim × f16 × tokens
});

test("no key_length: llama.cpp's embedding_length / head_count, cited; no output tensor: tied", () => {
  const g = parseGguf(qwen3({ "qwen3.attention.key_length": { t: "u32", v: 0 } }, [
    { name: "token_embd.weight", ne: [256, 1000], type: F16 }, { name: "blk.0.a", ne: [256], type: 0 }, { name: "blk.1.a", ne: [256], type: 0 },
  ]));
  delete g.meta["qwen3.attention.key_length"]; delete g.meta["qwen3.attention.value_length"];
  const lm = localModel("t.gguf", [g], []);
  assert.equal(lm.model.fields.head_dim.value, 256 / 8);
  assert.ok(lm.model.fields.head_dim.sources![0].url.includes("llama-model.cpp"));
  assert.equal(lm.model.fields.tie_word_embeddings.value, true);
});

test("a special architecture borrows the KV shape of the profile with the same size, and refuses without one", () => {
  const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
  const p = JSON.parse(readFileSync(join(root, "data/models/qwen--qwen3.6-27b.json"), "utf8"));
  const prof: ModelRec = { id: p.id, status: p.status, attention: p.architecture.attention, fields: p.fields };
  const v = (k: string) => p.fields[k].value as number;
  const g = parseGguf(gguf({
    "general.architecture": { t: "str", v: "qwen35" }, "general.name": { t: "str", v: "Qwen3.6 27B" },
    "qwen35.block_count": { t: "u32", v: v("num_hidden_layers") }, "qwen35.embedding_length": { t: "u32", v: v("hidden_size") },
    "qwen35.attention.head_count": { t: "u32", v: v("num_attention_heads") }, "qwen35.context_length": { t: "u32", v: 262144 },
  }, [{ name: "token_embd.weight", ne: [256, 10], type: F16 }, ...Array.from({ length: v("num_hidden_layers") }, (_, i) => ({ name: `blk.${i}.w`, ne: [256, 4], type: Q8_0 }))]));
  assert.deepEqual(matchProfiles(g, [prof]).map((m) => m.id), [p.id]);
  const lm = localModel("q.gguf", [g], [prof]);
  assert.equal(lm.kvFrom, p.id);
  assert.equal(lm.model.attention, prof.attention);
  assert.deepEqual(lm.model.fields.layer_types.value, p.fields.layer_types.value);
  assert.throws(() => localModel("q.gguf", [g], []), GgufError);
});

test("a split model needs every shard", () => {
  const g = parseGguf(qwen3({ "split.count": { t: "u32", v: 2 } }));
  assert.throws(() => localModel("m-00001-of-00002.gguf", [g], []), GgufError);
  const lm = localModel("m-00001-of-00002.gguf", [g, { ...g, tensors: [] } as Gguf], []);
  assert.equal(lm.model.id, "local/m");
});
