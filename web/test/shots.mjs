// Screenshots of every page at desktop and phone width: `node test/shots.mjs <base url> <out dir>`. The same list runs against the old
// site (the baseline) and the new one; test/diff.mjs compares the two folders.
import { chromium } from "playwright-core";
import { existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";

const [base, out, only] = process.argv.slice(2); // only: "fit,curve" to shoot a few pages
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const Q = "?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&quant=Q4_K_M&ctx=32768";
export const PAGES = [
  ["home", "/" + Q], ["fit", "/fit.html" + Q], ["curve", "/curve.html" + Q], ["layers", "/layers.html" + Q], ["gpugrid", "/gpugrid.html" + Q + "&gpus=nvidia-rtx-4090,nvidia-rtx-4090"],
  ["matrix", "/matrix.html" + Q], ["serve", "/serve.html" + Q], ["roofline", "/roofline.html" + Q], ["compare", "/compare.html" + Q], ["game", "/game.html"],
  ["fit-big", "/fit.html?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&quant=Q8_0&ctx=131072"],
  // Search-engine pages (prerendered, no script).
  ["seo-index", "/vram/"], ["seo-pair", "/vram/qwen-qwen3.5-27b/nvidia-rtx-4090.html"], ["seo-en", "/en/vram/qwen-qwen3.5-27b/nvidia-rtx-4090.html"],
];
const SIZES = [["d", 1440, 900], ["m", 390, 844]];
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
for (const [sz, width, height] of SIZES) {
  const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1, reducedMotion: "reduce" });
  for (const [name, path] of PAGES.filter(([n]) => !only || only.split(",").includes(n))) {
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto(base + path);
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1500); // number tweens and worker answers
    await page.screenshot({ path: `${out}/${name}-${sz}.png`, fullPage: true, animations: "disabled" });
    if (errors.length) console.log(name, sz, "errors:", errors.join(" | "));
    await page.close();
  }
  await ctx.close();
}
await browser.close();
console.log("done", out);
