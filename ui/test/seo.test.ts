// Search-engine pages: numbers equal the engine's, links point into the app, sitemap is absolute and escaped.
// The pages themselves are Svelte (web/src/lib/seo/), which escapes text; web/test/smoke.mjs checks a built page has no script.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { fitMemory } from "../../engine/src/fit.ts";
import { fitInput, type UiData } from "../src/fitbar.ts";
import { esc, indexPage, modelSlug, pairPage, pairPath, robots, seoHardware, seoModels, sitemap, SITE } from "../src/seo.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const read = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
const quant = read("data/quant/llama-cpp-gguf.json");
const rec = (f: string) => { const m = read(`data/models/${f}.json`); return { id: m.id, status: m.status, attention: m.architecture.attention, fields: m.fields }; };
const data: UiData = {
  relErr: { value: 0.25, label: "test", source: "test" },
  models: [rec("google--gemma-4-31b-it"), rec("qwen--qwen3.5-27b")],
  hardware: ["nvidia-rtx-4090", "nvidia-rtx-5090"].map((id) => read(`data/hardware/${id}.json`)),
  quants: Object.entries(quant.entries).map(([id, entry]) => ({ id, measured_on: quant.measured_on, entry: entry as never })),
};
const [m, h] = [data.models[0], data.hardware[0]];

test("slug and path are plain url text, one per model", () => {
  assert.equal(modelSlug("google/gemma-4-31B-it"), "google-gemma-4-31b-it");
  assert.equal(pairPath(m, h), "vram/google-gemma-4-31b-it/nvidia-rtx-4090.html");
  assert.equal(new Set(data.models.map((x) => modelSlug(x.id))).size, data.models.length);
});

test("pair page: engine numbers, one row per quant, link into the app", () => {
  const p = pairPage(data, m, h, data.models, data.hardware);
  const r = fitMemory(fitInput(data, { model: m.id, hw: h.id, quant: "Q4_K_M", kv: "f16", ctx: 32768, seq: 1 }));
  assert.ok(p.answer.includes(`${(r.used.typical / 1e9).toFixed(1)} GB`));
  assert.equal(p.rows.length, data.quants.length);
  assert.ok(p.rows.every((row) => row.cells.length === p.columns.length - 1));
  assert.equal(p.head.url, `${SITE}/vram/google-gemma-4-31b-it/nvidia-rtx-4090.html`);
  assert.ok(p.tune.startsWith("/fit.html?model=google%2Fgemma-4-31B-it&hw=nvidia-rtx-4090"));
  assert.ok(p.cardLinks.some(([href]) => href === "/vram/google-gemma-4-31b-it/nvidia-rtx-5090.html")); // the same model on the other card
});

test("sitemap escapes its urls", () => {
  assert.equal(esc(`<a href="x">&'`), "&lt;a href=&quot;x&quot;&gt;&amp;&#39;");
  assert.ok(sitemap(["vram/a&b.html"]).includes("<loc>" + SITE + "/vram/a&amp;b.html</loc>"));
});

test("index links every pair; sitemap and robots use the absolute site url", () => {
  const p = indexPage(data, data.models, data.hardware);
  const hrefs = p.rows.flatMap((row) => row.cells.map((c) => c.href ?? ""));
  assert.equal(hrefs.filter((x) => /^\/vram\/[^"]+\.html$/.test(x)).length, data.models.length * data.hardware.length);
  const sm = sitemap(["vram/", pairPath(m, h)]);
  assert.ok(sm.includes(`<loc>${SITE}/vram/</loc>`) && sm.includes(`<loc>${SITE}/${pairPath(m, h)}</loc>`));
  assert.ok(robots().includes(`Sitemap: ${SITE}/sitemap.xml`));
});

test("seoModels: trending first, at most n; seoHardware keeps only cards present in the data", () => {
  assert.deepEqual(seoModels({ ...data, trending: [data.models[1].id] }, 1).map((x) => x.id), [data.models[1].id]);
  assert.equal(seoModels(data, 5).length, 2);
  assert.deepEqual(seoHardware(data).map((x) => x.id), ["nvidia-rtx-5090", "nvidia-rtx-4090"]);
});

test("pages carry the share image and og.png is served at the root", () => {
  assert.ok(readFileSync(join(root, "web/src/lib/seo/Shell.svelte"), "utf8").includes('<meta property="og:image" content="{seo.SITE}/og.png" />'));
  assert.ok(readFileSync(join(root, "web/src/routes/+page.svelte"), "utf8").includes('property="og:image"'));
  assert.ok(existsSync(join(root, "web/static/og.png")));
});

test("English pages: own path, English text and hardware names, hreflang both ways", async () => {
  const { hwName, indexPath } = await import("../src/seo.ts");
  const en = pairPage(data, m, h, data.models, data.hardware, "en");
  const vi = pairPage(data, m, h, data.models, data.hardware, "vi");
  assert.equal(en.path, "en/vram/google-gemma-4-31b-it/nvidia-rtx-4090.html");
  assert.ok(en.head.lang === "en" && en.head.title === "Can gemma-4-31B-it run on RTX 4090? VRAM needed");
  assert.ok(!/[ạảãàáâấầẩẫậăắằẳẵặêếềểễệôốồổỗộơớờởỡợưứừửữựđ]/.test(JSON.stringify(en)), "no Vietnamese left on the English page");
  assert.equal(en.head.other.path, `/${vi.path}`);
  for (const page of [en, vi]) {
    assert.deepEqual(page.head.alternates.slice(0, 2), [["vi", `${SITE}/${vi.path}`], ["en", `${SITE}/${en.path}`]]);
  }
  assert.ok(en.cardLinks.some(([href]) => href === "/en/vram/google-gemma-4-31b-it/nvidia-rtx-5090.html")); // links stay in English
  assert.ok(en.tune.startsWith("/en/fit.html?model=") && en.split.startsWith("/en/gpugrid.html?") && vi.tune.startsWith("/fit.html?")); // and so does the app
  assert.equal(indexPage(data, data.models, data.hardware, "en").path, "en/vram/index.html");
  assert.equal(indexPath("en"), "en/vram/");
  const apple = { ...h, name: "Apple M3 Ultra (GPU 80 nhân)" }, gb200 = { ...h, name: "NVIDIA GB200 (một GPU)" };
  assert.equal(hwName(apple, "en"), "Apple M3 Ultra (80-core GPU)");
  assert.equal(hwName(gb200, "en"), "GB200 (single GPU)");
});
