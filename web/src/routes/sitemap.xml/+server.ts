import { seoData } from "#lib/seo/server.ts";
import { seo } from "#lib/vm.ts";
export const prerender = true;
export function GET() {
  const { models, cards } = seoData();
  const paths = seo.LANGS.flatMap((l) => [seo.indexPath(l), ...models.flatMap((m) => cards.map((h) => seo.pairPath(m, h, l)))]);
  return new Response(seo.sitemap(paths), { headers: { "content-type": "application/xml" } });
}
