import { test } from "node:test";
import assert from "node:assert/strict";
import { carry, DESC, PAGES } from "../src/nav.ts";
import { existsSync, readFileSync } from "node:fs";
import { setLang } from "../src/i18n.ts";

const q = (s: string) => new URLSearchParams(s);

test("9 views and the game, each with a title, in both languages", () => {
  for (const l of ["vi", "en"] as const) {
    setLang(l);
    assert.equal(PAGES().length, 11); // home + 9 views + the game
    for (const [, t, label] of PAGES()) { assert.ok(t.length > 0); assert.ok(label.length > 0 && label.length <= 20, `nav label too long: ${label}`); } // short names, not the question
  }
  assert.equal(PAGES()[1][1], "Check a setup");
  setLang("vi");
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

test("gpu count: ngpu of hw into the grid; a grid list left in a query never sets the count", () => {
  assert.equal(carry(q("model=m&hw=h&ngpu=3"), "gpugrid.html").get("gpus"), "h,h,h");
  assert.equal(carry(q("model=m&hw=h&ngpu=3"), "curve.html").get("ngpu"), "3"); // shared: kept for the views with a count
  // The count the user picked wins over a stale list: the grid writes hw and ngpu itself (stackOf), carry does not guess them.
  assert.equal(carry(q("hw=h&gpus=h,h,h"), "fit.html").get("ngpu"), null);
  assert.equal(carry(q("hw=h&ngpu=2&gpus=h,h,h"), "curve.html").get("ngpu"), "2");
  assert.equal(carry(q("gpus=h1,h2"), "fit.html").get("hw"), "h1");
  assert.equal(carry(q("hw=h&ngpu=x"), "gpugrid.html").get("gpus"), "h"); // junk count: one GPU
});

test("compare columns carry their GPU count both ways", () => {
  assert.equal(carry(q("model=m&hw=h&quant=q4&ctx=4096&ngpu=2"), "compare.html").get("c"), "m,h,q4,4096,2");
  assert.equal(carry(q("model=m&hw=h&quant=q4&ctx=4096&ngpu=1"), "compare.html").get("c"), "m,h,q4,4096");
  assert.equal(carry(q("c=a,h1,q4,1024,3&c=b,h2,q8,2048&pin=0&ngpu=1"), "fit.html").get("ngpu"), "3");
  assert.equal(carry(q("c=a,h1,q4,1024,3&c=b,h2,q8,2048&pin=1&ngpu=3"), "fit.html").get("ngpu"), null); // the pinned column has one GPU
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

// The app is web/ (SvelteKit): one route per view under web/src/routes/(app)/, the home page at web/src/routes/+page.svelte.
const web = new URL("../../web/", import.meta.url);
test("every view of the nav has a route, a title and a description for its head", () => {
  for (const [page] of PAGES().filter((p) => p[0] !== "index.html")) {
    assert.ok(existsSync(new URL(`src/routes/(app)/${page}/+page.svelte`, web)), page);
    assert.ok(DESC()[page], page);
  }
});

test("view-transition names exist only while a transition runs (a name at rest puts the dropdowns under the view)", () => {
  const css = readFileSync(new URL("static/site.css", web), "utf8");
  const rules = css.split("\n").filter((l) => /view-transition-name:\s*(?!none)/.test(l));
  assert.ok(rules.length > 0);
  for (const l of rules) assert.match(l, /^\.vt /, l);
});
