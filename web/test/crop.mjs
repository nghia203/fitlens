// Two screenshots cropped side by side, to look at a difference diff.mjs found: node test/crop.mjs a.png b.png x y w h out.png
import { chromium } from "playwright-core";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
const [a, b, x, y, w, h, out] = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: process.env.CHROME ?? `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome` });
const page = await browser.newPage({ viewport: { width: 2 * +w + 10, height: +h } });
const u = (p) => `data:image/png;base64,${readFileSync(p).toString("base64")}`;
await page.setContent(`<body style="margin:0;display:flex;gap:10px;background:#f0f"><div style="width:${w}px;height:${h}px;overflow:hidden"><img src="${u(a)}" style="margin:-${y}px 0 0 -${x}px"></div><div style="width:${w}px;height:${h}px;overflow:hidden"><img src="${u(b)}" style="margin:-${y}px 0 0 -${x}px"></div></body>`);
await page.waitForTimeout(300);
await page.screenshot({ path: out });
await browser.close();
