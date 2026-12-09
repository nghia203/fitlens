// Shared script for the 8 view pages: the question nav and the ⓘ tips. Each view keeps its own state in the query string; a link carries the keys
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
  document.body.prepend(nav);
  nav.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" }); // horizontal strip on narrow screens

  // Explanations stay out of the way: an element with class "tip" shows as an ⓘ button (with its data-label, if any)
  // and its content opens on hover, focus or tap. Page-level tips ("tip page") join into one ⓘ next to the title.
  const h1 = document.querySelector("h1");
  const pageTips = [...document.querySelectorAll<HTMLElement>(".tip.page")];
  if (h1 && pageTips.length) {
    const first = pageTips[0];
    for (const t of pageTips.slice(1)) { first.append(...t.childNodes); t.remove(); }
    const head = Object.assign(document.createElement("div"), { className: "head" });
    h1.before(head);
    head.append(h1, first);
  }
  let n = 0;
  const ensure = (t: HTMLElement) => {
    let btn = t.querySelector<HTMLButtonElement>(":scope > .tip-btn"), pop = t.querySelector<HTMLElement>(":scope > .tip-pop");
    if (btn && pop && t.childNodes.length === 2) return;
    if (!btn) {
      btn = Object.assign(document.createElement("button"), { type: "button", className: "tip-btn" });
      btn.append(t.dataset.label ?? "", Object.assign(document.createElement("span"), { className: "tip-i", textContent: "i" }));
      if (!t.dataset.label) btn.setAttribute("aria-label", "Giải thích");
    }
    if (!pop) pop = Object.assign(document.createElement("span"), { className: "tip-pop", id: `tip-${++n}`, role: "tooltip" });
    btn.setAttribute("aria-describedby", pop.id);
    pop.append(...[...t.childNodes].filter((c) => c !== btn && c !== pop));
    t.replaceChildren(btn, pop);
  };
  // Views rewrite tip content on every render (textContent / replaceChildren), so wrap again whenever it changes.
  const scan = () => document.querySelectorAll<HTMLElement>(".tip").forEach(ensure);
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  scan();
  // shortcut: views end headlines with " — dùng dữ liệu chưa xác minh"; shown here as a badge. Move into the views if headlines get markup.
  const SUFFIX = " — dùng dữ liệu chưa xác minh";
  const badge = () => document.querySelectorAll<HTMLElement>("#verdict, #summary, p.verdict").forEach((p) => {
    const t = p.firstChild;
    if (t?.nodeType !== Node.TEXT_NODE || !t.textContent!.includes(SUFFIX)) return;
    t.textContent = t.textContent!.replace(SUFFIX, "");
    p.append(Object.assign(document.createElement("span"), { className: "badge", textContent: "chưa xác minh" }));
  });
  new MutationObserver(badge).observe(document.body, { childList: true, subtree: true, characterData: true });
  badge();
  // Open towards the side with room; Escape closes.
  document.addEventListener("pointerover", (e) => place((e.target as Element).closest?.(".tip")));
  document.addEventListener("focusin", (e) => place((e.target as Element).closest?.(".tip")));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && (document.activeElement as HTMLElement)?.classList.contains("tip-btn")) (document.activeElement as HTMLElement).blur(); });
  function place(t: Element | null | undefined) {
    if (t) t.classList.toggle("tip-left", t.getBoundingClientRect().left > innerWidth / 2);
  }
}
