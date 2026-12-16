import { test } from "node:test";
import assert from "node:assert/strict";
import { carry, PAGES } from "../src/site.ts";

const q = (s: string) => new URLSearchParams(s);

test("8 pages, each with a title", () => {
  assert.equal(PAGES.length, 9); // home + 8 views
  for (const [, t, label] of PAGES) { assert.ok(t.length > 0); assert.ok(label.length > 0 && label.length <= 20, `nav label too long: ${label}`); } // short names, not the question
});

test("shared keys carry over, view-only keys drop", () => {
  const out = carry(q("model=m&hw=h&quant=q4&kv=q8_0&ctx=4096&seq=2&unit=GiB&theme=dark&part=kv&sel=x"), "curve.html");
  assert.equal(out.toString(), "model=m&hw=h&quant=q4&kv=q8_0&ctx=4096&seq=2&unit=GiB"); // theme is dropped: one dark theme
});

test("to compare: one column from the current config", () => {
  assert.equal(carry(q("model=m&hw=h&quant=q4&ctx=4096&theme=dark"), "compare.html").toString(), "c=m%2Ch%2Cq4%2C4096");
  assert.equal(carry(q(""), "compare.html").toString(), "");
});

test("from compare: the pinned column", () => {
  const out = carry(q("c=a,h1,q4,1024&c=b,h2,q8,2048&pin=1"), "index.html");
  assert.equal(out.toString(), "model=b&hw=h2&quant=q8&ctx=2048");
});

test("gpu grid: hw becomes gpus and back", () => {
  assert.equal(carry(q("model=m&hw=h"), "gpugrid.html").get("gpus"), "h");
  assert.equal(carry(q("gpus=h1,h2"), "gpugrid.html").get("gpus"), "h1,h2");
  assert.equal(carry(q("gpus=h1,h2"), "index.html").get("hw"), "h1");
});

test("-ub is carried between views", () => {
  assert.equal(carry(new URLSearchParams("model=m&ub=1024&junk=1"), "layers.html").get("ub"), "1024");
});

test("a view that lacks an option keeps its last value (vLLM view has no -ub / --swa-full / quant)", async () => {
  const { mergeQuery } = await import("../src/nav.ts");
  const prev = "?model=a&hw=h&quant=Q4_K_M&kv=f16&ctx=32768&seq=2&ub=1024&swa=1&nku=1&unit=GB";
  const serve = "?model=a&hw=h&wdtype=bf16&kv=fp8&block=16&users=8&unit=GB";
  const q = new URLSearchParams(mergeQuery(serve, prev));
  assert.equal(q.get("kv"), "fp8"); // the view's own value wins
  assert.equal(q.get("quant"), "Q4_K_M");
  assert.equal(q.get("seq"), "2");
  assert.equal(q.get("ub"), "1024");
  assert.equal(q.get("swa"), "1");
  assert.equal(q.get("nku"), "1");
  assert.equal(q.get("users"), "8");
  assert.equal(mergeQuery("", ""), "");
});

test("rangeGB: one number when both ends round the same", async () => {
  const { rangeGB } = await import("../src/kit.ts");
  assert.equal(rangeGB({ low: 0.8e9, typical: 0.8e9, high: 0.8e9 }, "GB"), "0.8 GB");
  assert.equal(rangeGB({ low: 16.8e9, typical: 18e9, high: 19.1e9 }, "GB"), "16.8 – 19.1 GB");
});
