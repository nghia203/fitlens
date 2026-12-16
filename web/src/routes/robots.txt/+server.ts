import { seo } from "#lib/vm.ts";
export const prerender = true;
export const GET = () => new Response(seo.robots(), { headers: { "content-type": "text/plain" } });
