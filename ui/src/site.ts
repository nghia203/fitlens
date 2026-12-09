// Shared script for the 8 view pages: the question nav and the ⓘ tips. Each view keeps its own state in the query string; a link carries the keys
// the target understands, so switching view keeps model / hardware / quant / context. Views drop unknown keys.
import { PAGES, carry } from "./nav.ts";
export { PAGES, carry };

// 18px line icons for the nav rail, one per page (shown alone when the rail is collapsed).
const ICONS: Record<string, string> = {
  "index.html": "M3 11l9-7 9 7v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
  "fit.html": "M3 8h18v8H3zM13 8v8",
  "curve.html": "M3 19l5-5 4 2 9-11",
  "layers.html": "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5",
  "gpugrid.html": "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
  "matrix.html": "M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16",
  "serve.html": "M9 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM3 20c0-3.3 2.7-6 6-6s6 2.7 6 6M17 11a2.5 2.5 0 1 0 0-5M21 19c0-2.4-1.6-4.4-4-5",
  "roofline.html": "M3 20L10 6h11M10 6v14",
  "compare.html": "M4 5h6v14H4zM14 9h6v10h-6z",
};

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
  const links = PAGES.map(([href, title, label]) => {
    const a = Object.assign(document.createElement("a"), { href, title });
    a.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[href] ?? ""}"/></svg><span class="lbl"></span>`;
    a.querySelector(".lbl")!.textContent = label; // the nav gets the short name, the tooltip the full question
    if (href === here) a.setAttribute("aria-current", "page");
    return a;
  });
  nav.append(...links);
  // Brand row with the collapse button; the state is kept per browser.
  const brand = document.createElement("div");
  brand.className = "brand";
  brand.innerHTML = `<a class="home" href="./" aria-label="FitLens, về trang chủ"><svg class="mark" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M16.5 16.5L21 21M8 11h6M11 8v6"/></svg><span class="name">FitLens</span></a>`;
  const homeLink = brand.querySelector<HTMLAnchorElement>("a.home")!;
  const toggle = Object.assign(document.createElement("button"), { type: "button", className: "nav-toggle" });
  const setNav = (collapsed: boolean) => {
    document.body.classList.toggle("nav-collapsed", collapsed);
    toggle.textContent = collapsed ? "»" : "«";
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.setAttribute("aria-label", collapsed ? "Mở rộng thanh điều hướng" : "Thu gọn thanh điều hướng");
    toggle.title = toggle.getAttribute("aria-label")!;
  };
  toggle.onclick = () => { const c = !document.body.classList.contains("nav-collapsed"); localStorage.setItem("fitlens:nav", c ? "collapsed" : "open"); setNav(c); };
  brand.append(toggle);
  // Charts drawn on a canvas (layers, serve) size themselves from the container and redraw on resize; the rail changes that width once its transition ends.
  document.body.addEventListener("transitionend", (e) => { if (e.target === document.body && e.propertyName === "grid-template-columns") dispatchEvent(new Event("resize")); });
  nav.prepend(brand);
  setNav(localStorage.getItem("fitlens:nav") === "collapsed");
  // Views rewrite the URL with replaceState, so read it when a link is about to be used.
  const refresh = () => links.forEach((a, i) => { const q = carry(stored(), PAGES[i][0]).toString(); a.href = (PAGES[i][0] === "index.html" ? "./" : PAGES[i][0]) + (q ? `?${q}` : ""); if (PAGES[i][0] === "index.html") homeLink.href = a.href; });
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

  // Wide SVG charts (drawn 800-1000 units across) keep a readable scale: under ~72% of that they scroll sideways instead of shrinking their text
  // to a few pixels. Views redraw by replacing children, so new charts are wrapped as they appear.
  const keepScale = () => document.querySelectorAll<SVGSVGElement>("svg[viewBox]").forEach((svg) => {
    const w = svg.viewBox.baseVal.width;
    if (w < 500 || svg.closest("nav, .pic, .tip, button") || svg.parentElement?.closest("svg") || svg.parentElement?.classList.contains("scroll-x")) return;
    svg.style.minWidth = `${Math.round(w * 0.72)}px`;
    const box = Object.assign(document.createElement("div"), { className: "scroll-x" });
    svg.replaceWith(box);
    box.append(svg);
  });
  new MutationObserver(keepScale).observe(document.body, { childList: true, subtree: true });
  keepScale();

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
