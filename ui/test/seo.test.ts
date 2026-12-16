// Search-engine pages: numbers equal the engine's, links point into the app, nothing unescaped, sitemap is absolute.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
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
  const { html } = pairPage(data, m, h, data.models, data.hardware);
  const r = fitMemory(fitInput(data, { model: m.id, hw: h.id, quant: "Q4_K_M", kv: "f16", ctx: 32768, seq: 1 }));
  assert.ok(html.includes(`${(r.used.typical / 1e9).toFixed(1)} GB`));
  assert.equal(html.match(/<tr><th scope="row">/g)?.length, data.quants.length);
  assert.ok(html.includes(`<link rel="canonical" href="${SITE}/vram/google-gemma-4-31b-it/nvidia-rtx-4090.html">`));
  assert.ok(html.includes(`href="/fit.html?model=google%2Fgemma-4-31B-it&amp;hw=nvidia-rtx-4090`));
  assert.ok(html.includes(`href="/vram/google-gemma-4-31b-it/nvidia-rtx-5090.html"`)); // the same model on the other card
  assert.ok(!html.includes("<script"));
});

test("escapes text that comes from data", () => {
  assert.equal(esc(`<a href="x">&'`), "&lt;a href=&quot;x&quot;&gt;&amp;&#39;");
  const evil = { ...m, id: `x/<img src=x onerror=alert(1)>` };
  const html = indexPage({ ...data, models: [evil] }, [evil], data.hardware).html;
  assert.ok(!html.includes("<img"));
});

test("index links every pair; sitemap and robots use the absolute site url", () => {
  const { html } = indexPage(data, data.models, data.hardware);
  assert.equal(html.match(/href="\/vram\/[^"]+\.html"/g)?.length, data.models.length * data.hardware.length);
  const sm = sitemap(["vram/", pairPath(m, h)]);
  assert.ok(sm.includes(`<loc>${SITE}/vram/</loc>`) && sm.includes(`<loc>${SITE}/${pairPath(m, h)}</loc>`));
  assert.ok(robots().includes(`Sitemap: ${SITE}/sitemap.xml`));
});

test("seoModels: trending first, at most n; seoHardware keeps only cards present in the data", () => {
  assert.deepEqual(seoModels({ ...data, trending: [data.models[1].id] }, 1).map((x) => x.id), [data.models[1].id]);
  assert.equal(seoModels(data, 5).length, 2);
  assert.deepEqual(seoHardware(data).map((x) => x.id), ["nvidia-rtx-5090", "nvidia-rtx-4090"]);
});

test("pages carry the share image and og.png ships in the workflow", () => {
  assert.ok(pairPage(data, m, h, data.models, data.hardware).html.includes(`<meta property="og:image" content="${SITE}/og.png">`));
  assert.ok(readFileSync(join(root, ".github/workflows/pages.yml"), "utf8").includes("ui/og.png"));
  assert.ok(readFileSync(join(root, "ui/index.html"), "utf8").includes('property="og:image"'));
});

test("English pages: own path, English text and hardware names, hreflang both ways", async () => {
  const { hwName, indexPath } = await import("../src/seo.ts");
  const en = pairPage(data, m, h, data.models, data.hardware, "en");
  const vi = pairPage(data, m, h, data.models, data.hardware, "vi");
  assert.equal(en.path, "en/vram/google-gemma-4-31b-it/nvidia-rtx-4090.html");
  assert.ok(en.html.includes('<html lang="en">') && en.html.includes("Can gemma-4-31B-it run on RTX 4090?"));
  assert.ok(!/[ạảãàáâấầẩẫậăắằẳẵặêếềểễệôốồổỗộơớờởỡợưứừửữựđ]/.test(en.html.replace(/lang="vi">Tiếng Việt/, "")), "no Vietnamese left on the English page");
  for (const page of [en, vi]) {
    assert.ok(page.html.includes(`<link rel="alternate" hreflang="vi" href="${SITE}/${vi.path}">`));
    assert.ok(page.html.includes(`<link rel="alternate" hreflang="en" href="${SITE}/${en.path}">`));
  }
  assert.ok(en.html.includes(`href="/en/vram/google-gemma-4-31b-it/nvidia-rtx-5090.html"`)); // links stay in English
  assert.equal(indexPage(data, data.models, data.hardware, "en").path, "en/vram/index.html");
  assert.equal(indexPath("en"), "en/vram/");
  const apple = { ...h, name: "Apple M3 Ultra (GPU 80 nhân)" }, gb200 = { ...h, name: "NVIDIA GB200 (một GPU)" };
  assert.equal(hwName(apple, "en"), "Apple M3 Ultra (80-core GPU)");
  assert.equal(hwName(gb200, "en"), "GB200 (single GPU)");
});
