// Pixel difference of the screenshots in two folders (same file names): `node test/diff.mjs <a> <b>`. Prints the share of differing
// pixels and the box that holds them; size changes are reported too. Runs in Chromium (canvas), no image library needed.
import { chromium } from "playwright-core";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";

const [a, b] = process.argv.slice(2);
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
const page = await browser.newPage();
for (const f of readdirSync(a).filter((f) => f.endsWith(".png")).sort()) {
  if (!existsSync(`${b}/${f}`)) { console.log(f.padEnd(22), "missing in", b); continue; }
  const url = (p) => `data:image/png;base64,${readFileSync(p).toString("base64")}`;
  const r = await page.evaluate(async ([ua, ub]) => {
    const load = (u) => new Promise((ok) => { const i = new Image(); i.onload = () => ok(i); i.src = u; });
    const [ia, ib] = await Promise.all([load(ua), load(ub)]);
    const w = Math.min(ia.width, ib.width), h = Math.min(ia.height, ib.height);
    const px = (img) => { const c = new OffscreenCanvas(w, h).getContext("2d"); c.drawImage(img, 0, 0); return c.getImageData(0, 0, w, h).data; };
    const da = px(ia), db = px(ib);
    let n = 0, x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (Math.abs(da[i] - db[i]) + Math.abs(da[i + 1] - db[i + 1]) + Math.abs(da[i + 2] - db[i + 2]) > 30) { n++; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    }
    return { pct: (100 * n / (w * h)).toFixed(2), box: n ? `${x0},${y0}–${x1},${y1}` : "", size: ia.height === ib.height && ia.width === ib.width ? "" : `${ia.width}x${ia.height} vs ${ib.width}x${ib.height}` };
  }, [url(`${a}/${f}`), url(`${b}/${f}`)]);
  console.log(f.padEnd(22), `${r.pct}%`.padStart(7), r.box.padEnd(24), r.size);
}
await browser.close();
