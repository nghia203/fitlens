// Shared nav for the 8 view pages. Each view keeps its own state in the query string; a link carries the keys
// the target understands, so switching view keeps model / hardware / quant / context. Views drop unknown keys.
import { TITLE as fit } from "./fitbar.ts";
import { TITLE as curve } from "./curve.ts";
import { TITLE as layers } from "./layers.ts";
import { TITLE as gpugrid } from "./gpugrid.ts";
import { TITLE as matrix } from "./matrix.ts";
import { TITLE as serve } from "./serve.ts";
import { TITLE as roofline } from "./roofline.ts";
import { TITLE as compare } from "./compare.ts";

export const PAGES = [
  ["index.html", fit], ["curve.html", curve], ["layers.html", layers], ["gpugrid.html", gpugrid],
  ["matrix.html", matrix], ["serve.html", serve], ["roofline.html", roofline], ["compare.html", compare],
] as const;

const SHARED = ["model", "hw", "quant", "kv", "ctx", "seq", "unit", "theme"];

// Query string for `page`, built from the current one. Compare packs model,hw,quant,ctx into `c`; the GPU grid lists `gpus`.
export function carry(from: URLSearchParams, page: string): URLSearchParams {
  const s = new URLSearchParams(from);
  const c = s.getAll("c");
  if (c.length) {
    const [model, hw, quant, ctx] = (c[Number(s.get("pin")) || 0] ?? c[0]).split(",");
    Object.entries({ model, hw, quant, ctx }).forEach(([k, v]) => v && s.set(k, v));
  }
  if (!s.get("hw") && s.get("gpus")) s.set("hw", s.get("gpus")!.split(",")[0]);
  const out = new URLSearchParams();
  for (const k of SHARED) if (s.get(k)) out.set(k, s.get(k)!);
  if (page === "compare.html") {
    const keep = ["unit", "theme"].filter((k) => out.get(k)).map((k) => [k, out.get(k)!]);
    const cfg = ["model", "hw", "quant", "ctx"].map((k) => out.get(k) ?? "");
    return new URLSearchParams(cfg.some(Boolean) ? [["c", cfg.join(",")], ...keep] : keep);
  }
  if (page === "gpugrid.html" && out.get("hw") && !s.get("gpus")) out.set("gpus", out.get("hw")!);
  if (page === "gpugrid.html" && s.get("gpus")) out.set("gpus", s.get("gpus")!);
  return out;
}

if (typeof document !== "undefined") {
  const here = location.pathname.split("/").pop() || "index.html";
  const nav = document.createElement("nav");
  nav.setAttribute("aria-label", "Các view");
  const links = PAGES.map(([href, title]) => {
    const a = Object.assign(document.createElement("a"), { href, textContent: title });
    if (href === here) a.setAttribute("aria-current", "page");
    return a;
  });
  nav.append(...links);
  // Views rewrite the URL with replaceState, so read it when a link is about to be used.
  const refresh = () => links.forEach((a, i) => { const q = carry(new URLSearchParams(location.search), PAGES[i][0]).toString(); a.href = PAGES[i][0] + (q ? `?${q}` : ""); });
  for (const ev of ["pointerover", "focusin", "click"]) nav.addEventListener(ev, refresh, { capture: true });
  refresh();
  const style = document.createElement("style");
  style.textContent = `nav{display:flex;flex-wrap:wrap;gap:.25rem .9rem;padding:.4rem 0;border-bottom:1px solid var(--c-muted);font-size:.9rem}
nav a{color:var(--c-fg);text-decoration:none}nav a:hover,nav a:focus{text-decoration:underline}
nav a[aria-current=page]{font-weight:700;color:var(--c-weights)}`;
  document.head.append(style);
  document.body.prepend(nav);
}
