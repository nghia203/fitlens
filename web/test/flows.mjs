// Moves around the site the way a user does (links, sidebar, logo, Back) and checks that every page reached in the browser looks the
// same as the same page loaded fresh: `node test/flows.mjs <base url>` (…/en for the English site). smoke.mjs mostly loads pages directly, which hides bugs that
// only show after a client-side navigation (state left over from the previous page). Exit code 1 on a failure.
import { chromium } from "playwright-core";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";

// motion: "reduce" (default) or "no-preference" to run with the view transitions on, as most users see them.
const [base, out = "/tmp/flows", motion = "reduce"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
let fails = 0;
const check = (name, ok, got = "") => { console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `  (got: ${got})`}`); if (!ok) fails++; };

// Share of pixels that differ between two PNG buffers (canvas in the page, no image library).
async function pixelDiff(page, a, b) {
  return page.evaluate(async ([ua, ub]) => {
    const load = (u) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.src = u; });
    const [ia, ib] = await Promise.all([load(ua), load(ub)]);
    if (ia.width !== ib.width || ia.height !== ib.height) return 100;
    const px = (img) => { const c = new OffscreenCanvas(img.width, img.height).getContext("2d"); c.drawImage(img, 0, 0); return c.getImageData(0, 0, img.width, img.height).data; };
    const da = px(ia), db = px(ib);
    let n = 0;
    for (let i = 0; i < da.length; i += 4) if (Math.abs(da[i] - db[i]) + Math.abs(da[i + 1] - db[i + 1]) + Math.abs(da[i + 2] - db[i + 2]) > 30) n++;
    return (100 * n) / (da.length / 4);
  }, [a, b].map((x) => `data:image/png;base64,${x.toString("base64")}`));
}

for (const [size, width, height] of [["desktop", 1440, 900], ["phone", 390, 844]]) {
  const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: motion });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  const settle = () => page.waitForLoadState("networkidle").then(() => page.waitForTimeout(1200));
  // Compared from the top: a fresh load restores the scroll before the data has drawn, so its position is not the user's.
  const shot = async () => { await page.mouse.move(0, 0); await page.evaluate(() => window.scrollTo(0, 0)); await page.waitForTimeout(200); return page.screenshot({ animations: "disabled" }); };
  let n = 0;
  // The page reached by `go` must look like the same URL loaded fresh (same session, so the same saved config).
  async function same(name, go) {
    await go(); await settle();
    // A link opens the new page at its top; Back and Forward restore the position instead.
    if (!/Back|Forward/.test(name)) { const y = await page.evaluate(() => window.scrollY); check(`${size}: ${name} opens at the top`, y === 0, String(y)); }
    const url = page.url(), a = await shot();
    await page.reload(); await settle();
    const b = await shot();
    const d = await pixelDiff(page, a, b);
    if (d > 0.5) { writeFileSync(`${out}/${size}-${++n}-${name}-nav.png`, a); writeFileSync(`${out}/${size}-${n}-${name}-fresh.png`, b); }
    check(`${size}: ${name} looks like a fresh load (${url.replace(base, "")})`, d <= 0.5, `${d.toFixed(2)}% differs`);
  }
  const open = async (sel) => { if (size === "phone" && sel.startsWith(".sidebar")) { await page.click(".tabbar button"); await page.waitForTimeout(300); } await page.click(sel); };

  await page.goto(`${base}/?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&quant=Q4_K_M&ctx=32768`); await settle();
  await same("home → tool (header button)", () => page.click("header.lp-nav a.btn.primary"));
  await same("tool → home (logo)", () => page.click(".topbar a.logo"));
  await same("home → tool (bento card)", () => page.click(".lp-bento a >> nth=1"));
  for (const v of ["fit", "find", "layers", "gpugrid", "matrix", "compare", "serve", "roofline", "game", "curve"]) await same(`sidebar → ${v}`, () => open(`.sidebar a[href*="/${v}.html"]`));
  await same("Back", () => page.goBack());
  await same("Back again", () => page.goBack());
  await same("Forward", () => page.goForward());
  await same("tool → home (logo) again", () => page.click(".topbar a.logo"));
  await same("home → tool (hardware tile)", async () => { await page.locator(".lp-tile >> nth=0").scrollIntoViewIfNeeded(); await page.click(".lp-tile >> nth=0"); });
  await same("Back to home", async () => { await page.goBack(); await settle(); check(`${size}: Back to home keeps the scroll position`, (await page.evaluate(() => window.scrollY)) > 300, String(await page.evaluate(() => window.scrollY))); });
  check(`${size}: no console errors`, errors.length === 0, errors.join(" | "));
  await ctx.close();
}
await browser.close();
console.log(fails ? `${fails} failed` : "all passed");
process.exit(fails ? 1 : 0);
