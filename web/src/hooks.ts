import type { Reroute } from "@sveltejs/kit/hooks";
// The English app and home page live under /en/ and draw the same routes as the Vietnamese ones (the root layout reads the language
// from the URL); the English search pages under /en/vram/ are routes of their own.
export const reroute: Reroute = ({ url }) => {
  const p = url.pathname;
  if (p.startsWith("/en/") && !p.startsWith("/en/vram/")) return p.slice(3);
};
