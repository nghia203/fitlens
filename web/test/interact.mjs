// Runs the same clicks and keys on two builds and compares a screenshot after each step: `node test/interact.mjs <old url> <new url> <out>`.
// Pins interaction behaviour (dropdowns, tabs, palette, popovers, sheets, chart clicks) the way shots.mjs pins first paint.
import { chromium } from "playwright-core";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";

const [A, B, out = "/tmp/interact"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
const Q = "?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&quant=Q4_K_M&ctx=32768";
// [name, page, steps]; a step is [action, selector or key, value?]
const DESKTOP = [
  ["fit-model-picker", "/fit.html" + Q, [["click", "[data-f=model] .picker"]]],
  // Not compared: typing in a picker. The old site kept the list's scroll, hiding the best matches; the new one goes back to the top.
  ["fit-hw-apple-tab", "/fit.html" + Q, [["click", "[data-f=hw] .picker"], ["click", '.pop-tabs button:has-text("Apple")']]],
  ["fit-quant-q8", "/fit.html" + Q, [["click", '[data-f=quant] [role=radio]:has-text("Q8_0")']]],
  ["fit-advanced", "/fit.html" + Q, [["click", "[data-f=adv] button"]]],
  ["fit-palette", "/fit.html" + Q, [["click", ".cmd"], ["type", "gemma 4090 8k"]]],
  ["fit-kv-part", "/fit.html" + Q, [["click", ".part-card >> nth=1"]]],
  ["curve-slider-key", "/curve.html" + Q, [["focus", "[data-f=ctx] input"], ["press", "ArrowRight"], ["press", "ArrowRight"]]],
  ["layers-click", "/layers.html" + Q, [["click", "g[role=button] >> nth=10"]]],
  ["gpugrid-add", "/gpugrid.html" + Q, [["click", 'button:has-text("Thêm GPU")']]],
  ["matrix-cell", "/matrix.html" + Q, [["click", "[role=gridcell] >> nth=7"]]],
  ["compare-add", "/compare.html" + Q, [["click", 'button:has-text("Thêm cấu hình")']]],
  ["roofline-part", "/roofline.html" + Q, [["click", ".card.stat >> nth=0"]]],
];
const PHONE = [
  ["m-config-sheet", "/fit.html" + Q, [["click", ".config-summary button"]]],
  ["m-config-sheet-picker", "/fit.html" + Q, [["click", ".config-summary button"], ["click", "[data-f=model] button"]]],
  ["m-more-sheet", "/fit.html" + Q, [["click", ".tabbar button:has-text('Thêm')"]]],
  ["m-inspector", "/fit.html" + Q, [["click", ".part-card >> nth=0"]]],
  ["m-matrix-cell", "/matrix.html" + Q, [["click", "[role=gridcell] >> nth=2"]]],
];
async function run(base, steps, page) {
  for (const [act, sel, val] of steps) {
    if (act === "click") await page.click(sel);
    else if (act === "type") await page.keyboard.type(sel);
    else if (act === "press") await page.keyboard.press(sel);
    else if (act === "focus") await page.focus(sel);
    await page.waitForTimeout(600);
  }
}
async function diff(page, a, b) {
  return page.evaluate(async ([ua, ub]) => {
    const load = (u) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.src = u; });
    const [ia, ib] = await Promise.all([load(ua), load(ub)]);
    if (ia.width !== ib.width || ia.height !== ib.height) return 100;
    const px = (img) => { const c = new OffscreenCanvas(img.width, img.height).getContext("2d"); c.drawImage(img, 0, 0); return c.getImageData(0, 0, img.width, img.height).data; };
    const da = px(ia), db = px(ib); let n = 0;
    for (let i = 0; i < da.length; i += 4) if (Math.abs(da[i] - db[i]) + Math.abs(da[i + 1] - db[i + 1]) + Math.abs(da[i + 2] - db[i + 2]) > 30) n++;
    return (100 * n) / (da.length / 4);
  }, [a, b].map((x) => `data:image/png;base64,${x.toString("base64")}`));
}
let fails = 0;
for (const [list, width, height] of [[DESKTOP, 1440, 900], [PHONE, 390, 844]]) {
  for (const [name, path, steps] of list) {
    const shots = [];
    for (const base of [A, B]) {
      const ctx = await browser.newContext({ viewport: { width, height }, reducedMotion: "reduce" });
      const page = await ctx.newPage();
      const errs = []; page.on("pageerror", (e) => errs.push(e.message));
      await page.goto(base + path); await page.waitForLoadState("networkidle"); await page.waitForTimeout(1200);
      try { await run(base, steps, page); } catch (e) { errs.push(`step failed: ${e.message.split("\n")[0]}`); }
      await page.mouse.move(0, 0); await page.waitForTimeout(300);
      shots.push({ png: await page.screenshot({ animations: "disabled" }), errs });
      await ctx.close();
    }
    const p = await browser.newPage();
    const d = await diff(p, shots[0].png, shots[1].png); await p.close();
    const errs = shots.map((s, i) => s.errs.map((e) => `${i ? "new" : "old"}: ${e}`)).flat();
    const ok = d <= 0.2 && !shots[1].errs.length;
    if (!ok) { fails++; writeFileSync(`${out}/${name}-old.png`, shots[0].png); writeFileSync(`${out}/${name}-new.png`, shots[1].png); }
    console.log(`${ok ? "ok  " : "FAIL"} ${name.padEnd(24)} ${d.toFixed(2)}% ${errs.join(" | ")}`);
  }
}
await browser.close();
console.log(fails ? `${fails} differ` : "all the same");
process.exit(fails ? 1 : 0);
