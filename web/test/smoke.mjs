// Clicks through the app like a user and checks what the old site did: `node test/smoke.mjs <base url>`. Exit code 1 on a failure.
// Same checks pass on the old site (ui/) and the new one (web/build), so they pin the behaviour across the migration.
import { chromium } from "playwright-core";
import { existsSync } from "node:fs";
import { homedir } from "node:os";

const base = process.argv[2];
const exe = `${homedir()}/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome`;
const browser = await chromium.launch({ executablePath: existsSync(exe) ? exe : process.env.CHROME });
const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: "reduce" });
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
let fails = 0;
const check = (name, ok, got = "") => { console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : `  (got: ${got})`}`); if (!ok) fails++; };
const settle = () => page.waitForTimeout(700);
const chips = () => page.$$eval(".config-summary .chip", (c) => c.map((x) => x.textContent).join(" | "));
const saved = () => page.evaluate(() => sessionStorage.getItem("fitlens:q") ?? "");

await page.goto(`${base}/fit.html?model=Qwen%2FQwen3.5-27B&hw=nvidia-rtx-4090&quant=Q4_K_M&ctx=32768`);
await page.waitForSelector(".part-card"); await settle();
check("address bar has no query after load", !(new URL(page.url())).search, page.url());
check("config read from the link", (await chips()) === "Qwen3.5-27B | RTX 4090 | Q4_K_M | 32K | KV f16", await chips());

// Inspector: a part card opens it, Escape closes it.
await page.click(".part-card >> nth=1"); await settle();
check("inspector opens on a part", await page.isVisible(".inspector #insp-title"), "");
check("inspector title", (await page.textContent("#insp-title"))?.includes("KV"), await page.textContent("#insp-title"));
await page.keyboard.press("Escape"); await settle();
check("Escape closes the inspector", !(await page.isVisible(".inspector #insp-title")), "");

// Quant segmented and the unit switch.
await page.click('[data-f=quant] [role=radio]:has-text("Q8_0")'); await settle();
check("quant click changes the numbers", (await page.textContent(".part-card .num"))?.startsWith("27.2"), await page.textContent(".part-card .num"));
await page.click('.topbar [role=radio]:has-text("GiB")'); await settle();
check("GiB switch", (await page.textContent(".part-card .num"))?.includes("GiB"), await page.textContent(".part-card .num"));
await page.click('.topbar [role=radio]:has-text("GB")'); await settle();

// Advanced options: sequences = 2.
await page.click("[data-f=adv] button"); await settle();
const seq = page.locator('.pop-form label:has-text("Số sequence") input');
await seq.fill("2"); await seq.press("Tab"); await settle();
await page.keyboard.press("Escape"); await settle();
check("advanced option saved", (await saved()).includes("seq=2"), await saved());

// Model picker: search and Enter.
await page.click("[data-f=model] .picker"); await settle();
await page.fill(".pop input", "gemma 4 31b"); await page.keyboard.press("Enter"); await settle();
check("model picker picks by search", (await chips()).startsWith("gemma-4-31B"), await chips());

// Every view through the sidebar keeps the config and shows no error.
for (const v of ["find", "curve", "layers", "gpugrid", "matrix", "roofline", "compare", "fit"]) {
  // A view's first visit loads its code: wait for the address, then let the view settle (a fixed wait failed on the live site).
  await page.click(`.sidebar a[href*="${v}.html"]`); await page.waitForURL(`**/${v}.html**`, { timeout: 15000 }).catch(() => {}); await page.waitForTimeout(1200);
  const s = await saved();
  check(`${v}: opens, keeps the model`, page.url().includes(`${v}.html`) && s.includes("gemma-4-31B") && !(await page.isVisible(".alert.error")), `${page.url()} ${s.slice(0, 80)}`);
}
check("seq kept across views", (await saved()).includes("seq=2"), await saved());
// vLLM's view lists only the models its pool model covers: with one it does not cover, it opens on another (as the old site did).
await page.click('.sidebar a[href*="serve.html"]'); await page.waitForTimeout(1500);
check("serve: opens with a vLLM model", page.url().includes("serve.html") && (await page.isVisible(".stat-value")) && !(await page.isVisible(".alert.error")), page.url());
// vLLM tensor parallel: two GPUs each hold half the weights and KV heads, so more than twice the users fit.
const maxUsers = async () => Number(await page.$eval('button.card.stat:has-text("Tối đa đồng thời") .stat-value', (e) => e.textContent.trim()));
const cap1 = await maxUsers();
await page.selectOption("[data-f=ngpu] select", "2"); await page.waitForTimeout(1500);
const cap2 = await maxUsers(), cmd = await page.textContent(".run-cmd pre");
check("serve: two GPUs hold more than twice the users", cap1 > 0 && cap2 > 2 * cap1, `${cap1} → ${cap2}`);
check("serve: per-GPU figures named, the command gets the flag", (await page.isVisible('.stat-label:has-text("Pool KV mỗi GPU")')) && (await page.isVisible("[data-tp]")) && cmd.includes("--tensor-parallel-size 2"), cmd);
await page.selectOption("[data-f=ngpu] select", "1"); await page.waitForTimeout(1000);
await page.click('.sidebar a[href*="fit.html"]'); await page.waitForTimeout(1200);
// llama.cpp b13413 KV types: q5_1 is 24 bytes per 32 values, 3/8 of f16, and the command passes it on.
const kvNum = async () => Number((await page.$eval(".part-card:has(.sw-kv) .num", (e) => e.textContent)).replace(/[^\d.]/g, ""));
await page.selectOption("[data-f=kv] select", "f16"); await settle();
const kf16 = await kvNum();
await page.selectOption("[data-f=kv] select", "q5_1"); await settle();
const k51 = await kvNum(), kvCmd = await page.textContent(".run-cmd pre");
check("fit: KV q5_1 is 3/8 of f16, the command passes it", kf16 > 1 && Math.abs(k51 - 0.375 * kf16) <= 0.1 + 0.02 * kf16 && kvCmd.includes("-ctk q5_1 -ctv q5_1"), `${kf16} → ${k51} | ${kvCmd}`);
await page.selectOption("[data-f=kv] select", "f16"); await settle();

// ⌘K: a question goes to the view with that config.
await page.keyboard.press("Control+k"); await settle();
await page.keyboard.type("qwen3.5 27b 5090 64k"); await settle();
await page.keyboard.press("Enter"); await page.waitForTimeout(1200);
check("palette answer applies", (await chips()) .startsWith("Qwen3.5-27B | RTX 5090") && (await chips()).includes("64K"), await chips());

// Reload keeps the config (sessionStorage).
await page.reload(); await page.waitForSelector(".part-card"); await settle();
check("reload keeps the config", (await chips()).startsWith("Qwen3.5-27B | RTX 5090"), await chips());

// GPU count (fit view): × 2 doubles the capacity and lists each GPU; the hardware list judges each card as two of it; the multi-GPU
// view opens with those GPUs, and identical GPUs there come back as the count.
await page.selectOption("[data-f=ngpu] select", "2"); await settle();
check("gpu count: chip, verdict text and one row per GPU", (await chips()).includes("2 × RTX 5090") && (await page.textContent(".verdict-text"))?.includes("2 × RTX 5090")
  && (await page.locator(".gpu-split > span").count()) === 2, await chips());
const optBadge = async (hw) => { await page.click("[data-f=hw] .picker"); await settle(); await page.fill(".pop input", hw);  await settle();
  const b = await page.getAttribute(".pop-list .opt >> nth=0 >> .badge", "class"); await page.keyboard.press("Escape"); await settle(); return b; };
await page.click('[data-f=quant] [role=radio]:has-text("Q8_0")'); await page.selectOption("[data-f=ngpu] select", "1"); await settle();
const one = await optBadge("RTX 3090");
await page.selectOption("[data-f=ngpu] select", "2"); await settle();
check("gpu count: the hardware list judges two of each card", /nofit/.test(one) && /fits/.test(await optBadge("RTX 3090")), `${one} → ${await optBadge("RTX 3090")}`);
await page.click('.sidebar a[href*="gpugrid.html"]'); await page.waitForTimeout(1500);
check("gpu count: the multi-GPU view opens with 2 GPUs", (await page.locator('section[aria-label^="GPU "]').count()) === 2, String(await page.locator('section[aria-label^="GPU "]').count()));
await page.click('button:has-text("Thêm GPU")'); await page.waitForTimeout(1200);
await page.click('.sidebar a[href*="fit.html"]'); await page.waitForTimeout(1200);
check("gpu count: 3 identical GPUs come back as × 3", (await chips()).includes("3 × RTX 5090"), await chips());
await page.selectOption("[data-f=ngpu] select", "1"); await page.click('[data-f=quant] [role=radio]:has-text("Q4_K_M")'); await settle();
check("gpu count: back to one GPU", (await chips()).startsWith("Qwen3.5-27B | RTX 5090 | Q4_K_M") && !(await page.isVisible(".gpu-split")), await chips());
// The grid's own keys stay on the grid: a GPU list left in the query used to set the count back to × 3 on the next view.
check("gpu count: the grid's GPU list does not follow to other views", !/gpus=|ngl=/.test(await page.evaluate(() => sessionStorage.getItem("fitlens:q"))), await page.evaluate(() => sessionStorage.getItem("fitlens:q")));
// The other "does it fit" views take the count too: they name "2 × RTX 5090" and the answer grows (more fitting cells or models,
// a longer sure context; Q8_0 there, as Q4_K_M already fits the full 256K on one card).
const quant = (q) => page.click(`[data-f=quant] [role=radio]:has-text("${q}")`);
for (const [v, sel, count, prep, undo] of [
  ["curve.html", ".verdict-text", () => page.textContent(".stat-value >> nth=0"), () => quant("Q8_0"), () => quant("Q4_K_M")],
  ["matrix.html", ".banner, .alert.info", () => page.locator('[role=gridcell][style*="status-fits-subtle"]').count()],
  ["find.html", ".banner", async () => Number((await page.textContent(".banner .t-body-l")).match(/(\d+) model/)?.[1])],
]) {
  await page.click(`.sidebar a[href*="${v}"]`); await page.waitForTimeout(1500);
  if (prep) { await prep(); await page.waitForTimeout(1200); }
  const one = await count();
  await page.selectOption("[data-f=ngpu] select", "2"); await page.waitForTimeout(1500);
  const two = await count(), text = await page.textContent(sel);
  check(`gpu count on ${v}: names 2 × RTX 5090, the answer grows`, text.includes("2 × RTX 5090") && (typeof one === "number" ? two > one : two !== one), `${one} → ${two} · ${text.slice(0, 80)}`);
  await page.selectOption("[data-f=ngpu] select", "1"); await settle();
  if (undo) { await undo(); await settle(); }
}
await page.click('.sidebar a[href*="fit.html"]'); await page.waitForTimeout(1200);
// Compare: "Add to compare" keeps the count; each column has its own, a column that differs from the pinned one is marked, and the
// pinned column's count comes back to the other views.
await page.selectOption("[data-f=ngpu] select", "2"); await settle();
await page.click('button:has-text("Thêm vào so sánh")'); await page.waitForTimeout(1500);
const colA = 'section[aria-label="Cấu hình A"]', colB = 'section[aria-label="Cấu hình B"]';
check("compare: the column keeps × 2", (await page.inputValue(`${colA} [data-f=ngpu] select`)) === "2", await page.inputValue(`${colA} [data-f=ngpu] select`));
await page.click('button:has-text("Thêm cấu hình")'); await page.waitForTimeout(800);
await page.selectOption(`${colB} [data-f=ngpu] select`, "1"); await page.waitForTimeout(1500);
const freeRow = (col) => page.textContent(`${col} .kv-row >> nth=2`);
check("compare: a column's own count, marked as a difference", (await page.getAttribute(`${colB} [data-f=ngpu]`, "class")).includes("diff")
  && !(await page.getAttribute(`${colA} [data-f=ngpu]`, "class")).includes("diff") && (await freeRow(colA)) !== (await freeRow(colB)), `${await freeRow(colA)} / ${await freeRow(colB)}`);
await page.click('.sidebar a[href*="fit.html"]'); await page.waitForTimeout(1200);
check("compare: the pinned column's count comes back", (await chips()).includes("2 × RTX 5090"), await chips());
// The columns stay on compare: they used to follow to the next view, whose links then opened on the pinned column, not on its config.
check("compare: the columns do not follow to other views", !/[?&](c|pin)=/.test(await page.evaluate(() => sessionStorage.getItem("fitlens:q"))), await page.evaluate(() => sessionStorage.getItem("fitlens:q")));
await page.selectOption("[data-f=ngpu] select", "1"); await settle();
// ⌘K: "2x3090" is two cards, with a verdict on them, and opens the setup on two cards.
await page.keyboard.press("Control+k"); await settle();
await page.keyboard.type("qwen3.5 27b 2x3090 q8"); await settle();
const ans = (await page.textContent(".p-item.answer")) ?? "";
check("palette: 2x3090 is two cards, with a verdict", ans.includes("2 × RTX 3090") && (await page.isVisible(".p-item.answer .badge")), ans);
await page.keyboard.press("Enter"); await page.waitForTimeout(1500);
check("palette: opens the setup on two cards", (await chips()).includes("2 × RTX 3090") && (await chips()).includes("Q8_0"), await chips());
await page.selectOption("[data-f=ngpu] select", "1"); await settle();
// ⌘K: different cards are one machine's GPUs: a verdict on the mix, and the multi-GPU view opens on them.
const gpuLegend = () => page.$$eval(".legend button", (b) => b.map((x) => x.textContent.trim()).filter((x) => x.startsWith("GPU")).join(" | "));
await page.keyboard.press("Control+k"); await settle();
await page.keyboard.type("qwen3.5 27b 3090 + 4090"); await settle();
const mixAns = (await page.textContent(".p-item.answer")) ?? "";
check("palette: 3090 + 4090 is one machine, with a verdict", mixAns.includes("RTX 3090 + RTX 4090") && (await page.isVisible(".p-item.answer .badge")), mixAns);
await page.keyboard.press("Enter"); await page.waitForTimeout(2000);
check("palette: opens the multi-GPU view on those cards", page.url().includes("gpugrid.html") && /^GPU 0 · RTX 3090(?! Ti).* \| GPU 1 · RTX 4090(?! D)/.test(await gpuLegend()), `${page.url()} ${await gpuLegend()}`);
await page.click('.sidebar a[href*="fit.html"]'); await page.waitForTimeout(1200);

// Phone: the "Thêm" tab opens the views sheet; the config chips open the sheet.
await page.setViewportSize({ width: 390, height: 844 }); await settle();
await page.click(".tabbar button"); await settle();
check("phone: views sheet", await page.evaluate(() => document.body.classList.contains("nav-sheet")), "");
await page.keyboard.press("Escape"); await settle();
await page.click(".config-summary .edit"); await settle();
check("phone: config sheet", await page.evaluate(() => document.querySelector(".configbar")?.classList.contains("open")), "");

// Each view: its first clickable number opens the Inspector.
await page.keyboard.press("Escape"); await settle();
await page.setViewportSize({ width: 1440, height: 900 });
const FIRST = { fit: ".part-card", find: "button.find-row", curve: "button.card.stat", layers: "button.card.stat", gpugrid: "[data-inspect]", matrix: "[role=gridcell]",
  serve: "button.card.stat", roofline: "button.card.stat", compare: ".kv-row" };
for (const [v, sel] of Object.entries(FIRST)) {
  await page.click(`.sidebar a[href*="${v}.html"]`); await page.waitForTimeout(1500);
  await page.click(`${sel} >> nth=0`); await page.waitForTimeout(500);
  check(`${v}: inspector`, await page.isVisible(".inspector #insp-title"), v);
  await page.keyboard.press("Escape"); await page.waitForTimeout(200);
}
// The game: a card loads with the engine's number, the day's game survives a reload, an overflow scores 0, the result page comes after
// five cards, and "see the arithmetic" opens the same setup with the same total.
await page.click('.sidebar a[href*="game.html"]'); await page.waitForSelector(".game-card"); await settle();
await page.click(".game-card >> nth=0"); await settle();
const takes = await page.textContent(".game-say"), plate = () => page.textContent(".gpu-plate span");
check("game: a card shows its size once loaded", /chiếm \d+\.\d GB: \d+\.\d GB trọng số/.test(takes.replace(/\s+/g, " ")), takes);
const before = await plate();
await page.reload(); await page.waitForSelector(".game-card"); await settle();
check("game: a reload keeps today's game", (await plate()) === before && !before.startsWith("0.0"), `${before} → ${await plate()}`);
await page.click(".game-acts .btn >> nth=1"); await settle();
check("game: one peek shows the hand", (await page.locator(".game-card .gb.on").count()) === 3 && (await page.isDisabled(".game-acts .btn >> nth=1")), "");
const playing = async () => (await page.locator(".gpu").count()) > 0 && (await page.getAttribute(".game-card", "aria-disabled")) !== "true";
for (let i = 0; i < 40 && (await playing()); i++) await page.click(".game-card >> nth=1");
check("game: past the memory the card scores 0", (await page.locator(".gpu.oom").count()) === 1 && (await page.textContent(".game-pips li >> nth=0")).includes("Tràn"), await plate());
for (let r = 1; r < 5; r++) {
  await page.click(".game-acts .primary"); await page.click(".game-card >> nth=0"); await page.click(".game-acts .primary");
}
const lastTakes = (await page.textContent(".game-say")).replace(/\s+/g, " ").match(/chiếm (\d+\.\d) GB/)?.[1], fitLink = await page.getAttribute(".game-say a", "href");
await page.click(".game-acts .primary"); await settle();
const pips = await page.$$eval(".game-pips b", (b) => b.map((x) => Number(x.textContent) || 0));
check("game: five cards, then the total and the four reference players", (await page.textContent(".game-total")).startsWith(String(pips.reduce((a, b) => a + b, 0))) && (await page.locator(".game-bars > div").count()) === 5, `${pips} ${await page.textContent(".game-total")}`);
await page.goto(base + fitLink); await page.waitForSelector(".verdict-text"); await settle();
check("game: the arithmetic link opens the same setup, same total", (await page.textContent(".verdict-text")).includes(`${lastTakes} GB`), `${lastTakes} | ${await page.textContent(".verdict-text")}`);
// Home: the ask bar opens the tool on the parsed config; the window changes model without leaving.
await page.goto(`${base}/`); await page.waitForSelector(".lp-tile"); await settle();
await page.fill("#ask-in", "gemma 4 31b 3090 8k"); await page.keyboard.press("Enter"); await page.waitForTimeout(1500);
check("home: ask opens the tool", page.url().includes("fit.html") && /^gemma-4-31B\S* \| RTX 3090 .*8K/.test(await chips()), `${page.url()} ${await chips()}`);
// Home: "compare" asks give one column per card named, in the order written.
await page.goto(`${base}/`); await page.waitForSelector(".lp-tile"); await settle();
await page.fill("#ask-in", "so sánh 3090 với 4090"); await page.keyboard.press("Enter"); await page.waitForTimeout(2500);
const cols = await page.$$eval('section[aria-label^="Cấu hình"] [data-f=hw] .picker-main, section[aria-label^="Cấu hình"] .picker[aria-label^="Phần cứng"] .picker-main', (e) => e.map((x) => x.textContent).join(" | "));
check("home: compare ask opens two columns, in order", page.url().includes("compare.html") && cols === "RTX 3090 | RTX 4090", `${page.url()} ${cols}`);
// Home: a GPU count opens the views that take one: the setup with a model, the reverse search without, a column each in compare.
const ask = async (s) => { await page.goto(`${base}/`); await page.waitForSelector(".lp-tile"); await settle(); await page.fill("#ask-in", s); await page.keyboard.press("Enter"); await page.waitForTimeout(2500); };
await ask("qwen3.5 27b 2x3090 32k");
check("home: a count opens the setup on two cards", page.url().includes("fit.html") && (await chips()).includes("2 × RTX 3090") && (await page.locator(".gpu-split > span").count()) === 2, `${page.url()} ${await chips()}`);
await ask("2x3090 chạy được gì?");
check("home: a count without a model opens the reverse search on two cards", page.url().includes("find.html") && (await page.textContent(".banner")).includes("2 × RTX 3090"), page.url());
await ask("so sánh 5090 với 2x3090");
const counts = await page.$$eval('section[aria-label^="Cấu hình"]', (s) => s.map((x) => x.querySelector("[data-f=ngpu] select")?.value ?? "-").join(" | "));
check("home: compare keeps each card's count", page.url().includes("compare.html") && counts === "1 | 2", `${page.url()} ${counts}`);
// Home: different cards without "compare" are one machine (the multi-GPU view, counts kept); "hay" / "or" weighs them (compare).
await ask("qwen3.5 27b trên 2x3090 + 4090");
check("home: a mix of cards opens the multi-GPU view on them", page.url().includes("gpugrid.html") && /^GPU 0 · RTX 3090(?! Ti).* \| GPU 1 · RTX 3090(?! Ti).* \| GPU 2 · RTX 4090(?! D)/.test(await gpuLegend()), `${page.url()} ${await gpuLegend()}`);
// The same card twice is a count, as "2x3090": the setup on two cards, not the multi-GPU view.
await ask("qwen3.5 27b trên 3090 + 3090");
check("home: \"3090 + 3090\" is two of the card", page.url().includes("fit.html") && (await chips()).includes("2 × RTX 3090") && (await page.locator(".gpu-split > span").count()) === 2, `${page.url()} ${await chips()}`);
await page.keyboard.press("Control+k"); await settle();
await page.keyboard.type("qwen3.5 27b 3090 + 3090"); await settle();
const twice = (await page.textContent(".p-item.answer")) ?? "";
check("palette: \"3090 + 3090\" is two of the card", twice.includes("2 × RTX 3090") && !twice.includes("+ RTX"), twice);
await page.keyboard.press("Escape"); await settle();
await ask("qwen3.5 27b 4090 hay 5090?");
const orCols = await page.$$eval('section[aria-label^="Cấu hình"] [data-f=hw] .picker-main, section[aria-label^="Cấu hình"] .picker[aria-label^="Phần cứng"] .picker-main', (e) => e.map((x) => x.textContent).join(" | "));
check("home: \"4090 hay 5090\" compares them", page.url().includes("compare.html") && orCols === "RTX 4090 | RTX 5090", `${page.url()} ${orCols}`);
// Search-engine pages: prerendered, no script, canonical and both languages linked.
// The models with pages follow the Hugging Face trending order of the build, so take the first pair the sitemap lists.
const pair = (await (await fetch(`${base}/sitemap.xml`)).text()).match(/<loc>[^<]*?(\/vram\/[^<]+\.html)<\/loc>/)[1];
await page.goto(`${base}${pair}`);
const seo = await page.evaluate(() => ({ scripts: document.scripts.length, canon: document.querySelector("link[rel=canonical]")?.getAttribute("href"),
  alt: [...document.querySelectorAll("link[rel=alternate]")].map((l) => l.getAttribute("hreflang")).join(","), rows: document.querySelectorAll("tr").length, lang: document.documentElement.lang }));
check("seo page: static, canonical, hreflang", seo.scripts === 0 && seo.canon?.endsWith(pair) && seo.alt === "vi,en,x-default" && seo.rows > 5 && seo.lang === "vi", JSON.stringify(seo));
// 24 attention, 4 KV, 16 / 48 Gated DeltaNet heads: vLLM cannot split them over 3 GPUs; the counts that work are named.
await page.goto(`${base}/serve.html?model=Qwen%2FQwen3.5-27B&hw=nvidia-h100-sxm&ngpu=3`); await page.waitForTimeout(2500);
check("serve: 3 GPUs refused, the counts that work named", (await page.textContent(".alert.error").catch(() => ""))?.includes("Số GPU dùng được: 1, 2, 4, 8"), await page.textContent(".alert").catch(() => "no alert"));
// Layers on several GPUs: llama.cpp's even split of 40 layers (+ output) over 2 GPUs is 0–20 | 21–39, marked and listed with their KV.
await page.goto(`${base}/layers.html?model=Qwen%2FQwen3.5-35B-A3B&hw=nvidia-rtx-3090&ngpu=2`); await page.waitForSelector("button.card.stat"); await settle();
const gpuLines = await page.$$eval("[data-gpus] li", (l) => l.map((x) => x.textContent).join(" | "));
check("layers: two GPUs, each with its layers and KV", /^GPU 0 · layer 0–20 · KV .* \| GPU 1 · layer 21–39 · KV /.test(gpuLines) && (await page.locator("svg text[data-gpu]").count()) === 2, gpuLines);
await page.goto(`${base}/en/vram/`);
check("seo index (en): lang and cells", (await page.evaluate(() => document.documentElement.lang)) === "en" && (await page.locator("td.v a").count()) > 100);
check("no console errors", errors.length === 0, errors.join(" | ").slice(0, 300));
await browser.close();
console.log(fails ? `${fails} failed` : "all passed");
process.exit(fails ? 1 : 0);
