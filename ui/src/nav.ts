// Pure part of the site nav (no DOM): the page list and the query string carried between views. Shared by site.ts and the home page.
import { TITLE as fit } from "./fitbar.ts";
import { TITLE as curve } from "./curve.ts";
import { TITLE as layers } from "./layers.ts";
import { TITLE as gpugrid } from "./gpugrid.ts";
import { TITLE as matrix } from "./matrix.ts";
import { TITLE as serve } from "./serve.ts";
import { TITLE as roofline } from "./roofline.ts";
import { TITLE as compare } from "./compare.ts";

export const PAGES = [
  ["index.html", "Trang chủ"], ["fit.html", fit], ["curve.html", curve], ["layers.html", layers], ["gpugrid.html", gpugrid],
  ["matrix.html", matrix], ["serve.html", serve], ["roofline.html", roofline], ["compare.html", compare],
] as const;

const SHARED = ["model", "hw", "quant", "kv", "ctx", "seq", "ub", "unit", "theme"];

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
