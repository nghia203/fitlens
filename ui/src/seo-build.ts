// Writes the search-engine pages into ui/seo/ (copied to the site root by the Pages workflow). Needs ui/dist/data.json (npm run ui:data).
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { UiData } from "./fitbar.ts";
import { indexPage, LANGS, pairPage, robots, seoHardware, seoModels, sitemap } from "./seo.ts";

const ui = join(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(ui, "seo");
const d: UiData = JSON.parse(readFileSync(join(ui, "dist", "data.json"), "utf8"));
const N_MODELS = Number(process.env.FITLENS_SEO_MODELS ?? 40);
const models = seoModels(d, N_MODELS), cards = seoHardware(d);

rmSync(out, { recursive: true, force: true });
const pages = LANGS.flatMap((l) => [indexPage(d, models, cards, l), ...models.flatMap((m) => cards.map((h) => pairPage(d, m, h, models, cards, l)))]);
for (const p of pages) {
  mkdirSync(dirname(join(out, p.path)), { recursive: true });
  writeFileSync(join(out, p.path), p.html);
}
writeFileSync(join(out, "sitemap.xml"), sitemap(pages.map((p) => p.path.replace(/index\.html$/, ""))));
writeFileSync(join(out, "robots.txt"), robots());
console.log(`seo: ${pages.length} pages (${LANGS.length} languages × (${models.length} models × ${cards.length} cards + index)) in ui/seo/`);
