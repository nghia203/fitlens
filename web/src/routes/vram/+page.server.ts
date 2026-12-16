import { indexLoad } from "#lib/seo/server.ts";
export const csr = false;
export const trailingSlash = "always"; // vram/index.html, as the links and the sitemap say
export const load = indexLoad;
