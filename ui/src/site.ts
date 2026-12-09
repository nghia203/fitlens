// Shared script for the 8 view pages: the question nav and the ⓘ tips. Each view keeps its own state in the query string; a link carries the keys
// the target understands, so switching view keeps model / hardware / quant / context. Views drop unknown keys.
import { PAGES, carry } from "./nav.ts";
export { PAGES, carry };

if (typeof document !== "undefined") {
  const here = location.pathname.split("/").pop() || "index.html";
  // Views keep their state in the query string. Keep it out of the address bar: it goes to sessionStorage (per tab) and links / reloads
  // bring it back. A link that arrives with a query (shared, or a nav click) is read by the view first, which then strips it.
  const KEY = "fitlens:q";
  const replace = history.replaceState.bind(history);
  history.replaceState = (data, title, url) => {
    const u = url == null ? null : new URL(String(url), location.href);
    if (!u?.search) return replace(data, title, url);
    sessionStorage.setItem(KEY, u.search);
    return replace(data, title, u.pathname + u.hash);
  };
  const stored = () => new URLSearchParams(location.search || sessionStorage.getItem(KEY) || "");
  if (!location.search && sessionStorage.getItem(KEY)) {
    const q = carry(stored(), here).toString();
    if (q) replace(null, "", `${location.pathname}?${q}`);
  }
  const nav = document.createElement("nav");
  nav.setAttribute("aria-label", "Các view");
  const links = PAGES.map(([href, title]) => {
    const a = Object.assign(document.createElement("a"), { href, textContent: title });
    if (href === here) a.setAttribute("aria-current", "page");
    return a;
  });
  nav.append(...links);
  // Views rewrite the URL with replaceState, so read it when a link is about to be used.
  const refresh = () => links.forEach((a, i) => { const q = carry(stored(), PAGES[i][0]).toString(); a.href = (PAGES[i][0] === "index.html" ? "./" : PAGES[i][0]) + (q ? `?${q}` : ""); });
  for (const ev of ["pointerover", "focusin", "click"]) nav.addEventListener(ev, refresh, { capture: true });
  refresh();
  const copy = Object.assign(document.createElement("button"), { type: "button", className: "copy-link", textContent: "Sao chép liên kết" });
  copy.onclick = async () => {
    const q = stored().toString(); // the whole state of this view, not only the keys other views understand
    await navigator.clipboard.writeText(location.origin + location.pathname + (q ? `?${q}` : ""));
    copy.textContent = "Đã sao chép";
    setTimeout(() => (copy.textContent = "Sao chép liên kết"), 1500);
  };
  nav.append(copy);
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
