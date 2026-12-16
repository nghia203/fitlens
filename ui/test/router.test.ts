import { test } from "node:test";
import assert from "node:assert/strict";
import { viewOf, VIEWS } from "../src/router.ts";
import { DESC, PAGES } from "../src/nav.ts";

const base = "https://example.org/fitlens/fit.html?model=x";
const at = (path: string) => viewOf(new URL(path, base), base);

test("router: only listed views of this site are taken over", () => {
  assert.equal(at("curve.html?ctx=4096"), "curve.html");
  assert.equal(at("fit.html"), "fit.html");
  assert.equal(at("index.html"), null); // home is its own page
  assert.equal(at("./"), null);
  assert.equal(at("unknown.html"), null);
  assert.equal(at("https://github.com/nghia203/fitlens"), null);
  assert.equal(at("https://example.org/other/fit.html"), null); // outside this site's folder
});

test("router: every view page of the site is in the app", () => {
  assert.deepEqual(Object.keys(VIEWS).sort(), PAGES.map((p) => p[0]).filter((p) => p !== "index.html").sort());
});

test("router: every view in the app has a title and a description for its head", () => {
  for (const page of Object.keys(VIEWS)) {
    assert.ok(PAGES.some((p) => p[0] === page), page);
    assert.ok(DESC[page], page);
  }
});

test("view-transition names exist only while a transition runs (a name at rest puts the dropdowns under the view)", async () => {
  const { readFileSync } = await import("node:fs");
  const css = readFileSync(new URL("../site.css", import.meta.url), "utf8");
  const rules = css.split("\n").filter((l) => /view-transition-name:\s*(?!none)/.test(l));
  assert.ok(rules.length > 0);
  for (const l of rules) assert.match(l, /^\.vt /, l);
});
