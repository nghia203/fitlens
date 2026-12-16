// Build-time data of the search-engine pages (prerendered, no script): data.json from static/, the model and card lists, one page each.
// The build deletes the __data.json SvelteKit writes beside each page (package.json "build"): csr = false, so nothing fetches it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { error } from "@sveltejs/kit";
import { seo } from "#lib/vm.ts";
import type { UiData } from "#lib/core.ts";

let cache: { d: UiData; models: ReturnType<typeof seo.seoModels>; cards: ReturnType<typeof seo.seoHardware> } | null = null;
export function seoData() {
  if (!cache) {
    const d: UiData = JSON.parse(readFileSync(join(process.cwd(), "static", "data.json"), "utf8"));
    cache = { d, models: seo.seoModels(d, Number(process.env.FITLENS_SEO_MODELS ?? 40)), cards: seo.seoHardware(d) };
  }
  return cache;
}
const langOf = (path: string): seo.Lang => (path.startsWith("/en/") ? "en" : "vi");

export const indexLoad = ({ url }: { url: URL }) => { const { d, models, cards } = seoData(); return { p: seo.indexPage(d, models, cards, langOf(url.pathname)) }; };
export function pairLoad({ url, params }: { url: URL; params: { model: string; hw: string } }) {
  const { d, models, cards } = seoData();
  const m = models.find((x) => seo.modelSlug(x.id) === params.model), h = cards.find((x) => x.id === params.hw);
  if (!m || !h) error(404, "not found");
  return { p: seo.pairPage(d, m, h, models, cards, langOf(url.pathname)) };
}
export const pairEntries = () => { const { models, cards } = seoData(); return models.flatMap((m) => cards.map((h) => ({ model: seo.modelSlug(m.id), hw: h.id }))); };
