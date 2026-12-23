// The English app: `node test/english.mjs <base url>`. Opens every page under /en/ (desktop and phone), opens its panels, and fails on
// Vietnamese text in what is shown (text, aria-label, title, placeholder). The only Vietnamese allowed is data.json text with no English
// in its `en` table (a source note added since; npm run data lists them); hardware names are translated by the app. Also: links stay under /en/, and the language switch goes both ways.
import { chromium } from "playwright-core";
import { existsSync } from "node:fs";
import { homedir } from "node:os";

const base = process.argv[2];
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
const data = await (await fetch(`${base}/data.json`)).json();
const V = /[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]/i;
const allowed = [];
(function walk(o, key) {
  if (typeof o === "string") { if (V.test(o) && key !== "name" && !Object.hasOwn(data.en ?? {}, o)) allowed.push(o); }
  else if (Array.isArray(o)) o.forEach((x) => walk(x, key));
  else if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) walk(v, k);
})(data);
// A data string shown whole (or a long piece of one): a short UI word that happens to sit inside a note does not count.
const isData = (s) => allowed.some((a) => s.includes(a) || (s.length >= 20 && a.includes(s)));
let fails = 0;
const check = (name, ok, got = "") => { console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `  (got: ${got})`}`); if (!ok) fails++; };

// Visible text nodes and labels with Vietnamese letters, minus data and the switch to Vietnamese.
const scan = (page) => page.evaluate((src) => {
  const V = new RegExp(src, "i"), out = new Set();
  const shown = (el) => el && el.getClientRects().length > 0 && getComputedStyle(el).visibility !== "hidden";
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n; (n = w.nextNode());) if (V.test(n.textContent) && shown(n.parentElement) && !n.parentElement.closest("[lang=vi]")) out.add(n.textContent.trim());
  for (const el of document.querySelectorAll("[aria-label], [title], [placeholder]"))
    for (const a of ["aria-label", "title", "placeholder"]) { const v = el.getAttribute(a); if (v && V.test(v) && el.getAttribute("lang") !== "vi") out.add(v); }
  return [...out];
}, V.source);
const leftover = async (page) => (await scan(page)).filter((s) => !isData(s));

const VIEWS = ["fit", "find", "curve", "layers", "gpugrid", "matrix", "serve", "roofline", "compare", "game"];
for (const [vw, vh] of [[1440, 900], [390, 844]]) {
  const ctx = await browser.newContext({ viewport: { width: vw, height: vh }, reducedMotion: "reduce" });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  const tag = vw > 500 ? "desktop" : "phone";
  await page.goto(`${base}/en/`); await page.waitForSelector(".lp-tile"); await page.waitForTimeout(500);
  check(`${tag} home: English`, (await leftover(page)).length === 0, (await leftover(page)).join(" | "));
  for (const v of VIEWS) {
    await page.goto(`${base}/en/${v}.html?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&ngpu=2`); // fit: two GPUs, so its per-GPU rows are read too
    await page.waitForSelector("#view > :not(.skel):not(.view-head)"); await page.waitForTimeout(1500);
    const found = new Set(await leftover(page));
    // Each clickable number opens the Inspector with its formula and inputs.
    const n = Math.min(8, await page.locator("[data-inspect]").count());
    for (let i = 0; i < n; i++) {
      const el = page.locator("[data-inspect]").nth(i);
      if (!(await el.isVisible())) continue;
      await el.click(); await page.waitForTimeout(150);
      for (const s of await leftover(page)) found.add(s);
      if (tag === "phone") { await page.keyboard.press("Escape"); await page.waitForTimeout(100); } // there the Inspector covers the page
    }
    await page.keyboard.press("Escape");
    if (tag === "desktop") {
      if (await page.isVisible("[data-f=adv] button")) { await page.click("[data-f=adv] button"); await page.waitForTimeout(200); for (const s of await leftover(page)) found.add(s); await page.keyboard.press("Escape"); }
      if (await page.isVisible("[data-f=hw] .picker")) { await page.click("[data-f=hw] .picker"); await page.waitForTimeout(200); for (const s of await leftover(page)) found.add(s); await page.keyboard.press("Escape"); }
    } else {
      await page.click(".tabbar button"); await page.waitForTimeout(200); for (const s of await leftover(page)) found.add(s); await page.keyboard.press("Escape");
      if (await page.isVisible(".config-summary .edit")) { await page.click(".config-summary .edit"); await page.waitForTimeout(300); for (const s of await leftover(page)) found.add(s); await page.keyboard.press("Escape"); }
    }
    check(`${tag} ${v}: English, inspector included`, found.size === 0, [...found].join(" | ").slice(0, 400));
  }
  // ⌘K answers in English.
  if (tag === "desktop") {
    await page.keyboard.press("Control+k"); await page.keyboard.type("qwen3.5 27b 5090 64k"); await page.waitForTimeout(400);
    check("palette: English", (await leftover(page)).length === 0, (await leftover(page)).join(" | "));
    await page.keyboard.press("Enter"); await page.waitForTimeout(800);
    check("palette: stays under /en/", page.url().includes("/en/"), page.url());
    // The sidebar keeps the language; the switch goes to the same page in Vietnamese and back.
    await page.click('.sidebar a[href*="matrix.html"]'); await page.waitForTimeout(1500);
    check("sidebar: stays under /en/ and English", page.url().includes("/en/matrix.html") && (await leftover(page)).length === 0, page.url());
    await page.click('.topbar a[hreflang="vi"]'); await page.waitForSelector("[role=gridcell]"); await page.waitForTimeout(500);
    check("switch to Vietnamese: same page, Vietnamese", new URL(page.url()).pathname === "/matrix.html" && (await page.textContent("h1"))?.includes("quant nào"), page.url());
    await page.click('.topbar a[hreflang="en"]'); await page.waitForSelector("[role=gridcell]"); await page.waitForTimeout(500);
    check("switch back to English", new URL(page.url()).pathname === "/en/matrix.html" && (await page.textContent("h1")) === "Which quant should I pick?", await page.textContent("h1"));
    await page.click(".topbar .logo"); await page.waitForSelector(".lp-tile");
    check("logo: English home", new URL(page.url()).pathname === "/en/" && (await page.textContent("h1"))?.includes("Which LLM fits"), page.url());
    await page.fill("#ask-in", "compare 3090 vs 4090"); await page.keyboard.press("Enter"); await page.waitForTimeout(2500);
    check("home ask: compare opens under /en/", page.url().includes("/en/compare.html") && (await page.locator("section[aria-label^='Setup']").count()) === 2, page.url());
  }
  check(`${tag}: no console errors`, errors.length === 0, errors.join(" | ").slice(0, 300));
  await ctx.close();
}
await browser.close();
console.log(fails ? `${fails} failed` : "all passed");
process.exit(fails ? 1 : 0);
