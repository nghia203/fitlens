import { seoData } from "#lib/seo/server.ts";
import { PAGES, path } from "#lib/core.ts";
import { seo } from "#lib/vm.ts";
export const prerender = true;
// The home page and the views of the app in both languages, then the catalogue and every model × card page.
export function GET() {
  const { models, cards } = seoData();
  const app = (l: "vi" | "en") => PAGES().map(([p]) => path(p, l).slice(1));
  const paths = seo.LANGS.flatMap((l) => [...app(l), seo.indexPath(l), ...models.flatMap((m) => cards.map((h) => seo.pairPath(m, h, l)))]);
  return new Response(seo.sitemap(paths), { headers: { "content-type": "application/xml" } });
}
