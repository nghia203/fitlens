// The one-page app: the shell (shell.ts) and the data load once; each view is a module that exports mount(env) and fills #view.
// Links to a view listed in VIEWS switch it in place (history.pushState); every other link (home, GitHub, a view not moved here yet) is a normal page load.
// Each view's own .html file stays as the entry point, so shared links and reloads work as before.
import { DESC, PAGES } from "./nav.ts";
import { beginView, hrefFor, leave, mountApp, restoreQuery, type App } from "./shell.ts";
import type { UiData } from "./fitbar.ts";
import { $, closePop, el, errorCard, loadData } from "./kit.ts";

export interface ViewEnv {
  app: App;
  data: UiData;
  // Runs when the view is left (timers, document listeners, anything outside #view that the view added).
  onDispose(fn: () => void): void;
}
type View = { mount(env: ViewEnv): Promise<void> | void };

// Views that live in the app. Dynamic import: a view's code loads the first time it is opened.
export const VIEWS: Record<string, () => Promise<View>> = {
  "fit.html": () => import("./main.ts"),
  "curve.html": () => import("./curve-main.ts"),
  "layers.html": () => import("./layers-main.ts"),
  "gpugrid.html": () => import("./gpugrid-main.ts"),
  "matrix.html": () => import("./matrix-main.ts"),
  "serve.html": () => import("./serve-main.ts"),
  "roofline.html": () => import("./roofline-main.ts"),
  "compare.html": () => import("./compare-main.ts"),
};

// The view file a URL points at, or null when it is not one of VIEWS (so the browser handles it).
export function viewOf(url: URL, base = location.href): string | null {
  const b = new URL(base);
  if (url.origin !== b.origin) return null;
  const dir = b.pathname.slice(0, b.pathname.lastIndexOf("/") + 1);
  if (!url.pathname.startsWith(dir)) return null;
  const file = url.pathname.slice(dir.length);
  return file in VIEWS ? file : null;
}

// The shell is shared, so a view that was left (but still has a request in flight) gets a handle whose calls do nothing.
const guarded = (app: App, alive: () => boolean): App => new Proxy(app, {
  get: (t, k) => { const v = Reflect.get(t, k); return typeof v === "function" ? (...a: unknown[]) => (alive() ? v.apply(t, a) : undefined) : v; },
});

const head = (page: string) => {
  const row = PAGES.find((p) => p[0] === page)!;
  return el("div", { className: "view-head" },
    el("div", {}, el("h1", { className: "t-h2", id: "title", textContent: row[1] }), el("p", { textContent: DESC[page] ?? "" })),
    el("div", { className: "actions", id: "actions" }));
};

export async function start() {
  const view = $("view");
  let data: UiData;
  const app = mountApp(viewOf(new URL(location.href)) ?? "fit.html");
  try { data = await loadData(); } catch (e) {
    $("content").replaceChildren(errorCard(`Không tải được dữ liệu: ${(e as Error).message}`, () => location.reload()));
    return;
  }
  app.setData(data);

  let disposers: (() => void)[] = [];
  let current = 0; // a newer navigation makes an older one that is still loading drop its result
  async function show(page: string) {
    const mine = ++current;
    disposers.forEach((f) => f());
    disposers = [];
    beginView(page);
    $("configbar").hidden = false; // compare hides it (every column has its own config)
    view.replaceChildren(head(page), el("div", { id: "content", style: "display:contents" },
      el("div", { className: "skel", style: "height:220px" }), el("div", { className: "skel", style: "height:140px" })));
    document.title = `FitLens — ${PAGES.find((p) => p[0] === page)![1]}`;
    try {
      const mod = await VIEWS[page]();
      if (mine !== current) return;
      let alive = true;
      disposers.push(() => { alive = false; });
      await mod.mount({ app: guarded(app, () => alive), data, onDispose: (f) => { disposers.push(f); } });
    } catch (e) {
      if (mine === current) $("content").replaceChildren(errorCard(`Không mở được view: ${(e as Error).message}`, () => location.reload()));
    }
  }

  // Go to a view in place. Returns false when the URL is not a view of the app.
  function go(href: string): boolean {
    const url = new URL(href, location.href);
    const page = viewOf(url);
    if (!page) return false;
    closePop();
    history.pushState(null, "", url.pathname + url.search);
    window.scrollTo(0, 0);
    void show(page);
    return true;
  }
  leave.go = (href) => { if (!go(href)) location.href = href; };

  document.addEventListener("click", (e) => {
    const a = (e.target as Element).closest?.("a[href]") as HTMLAnchorElement | null;
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || a.target || a.hasAttribute("download")) return;
    const page = viewOf(new URL(a.href));
    if (!page) return;
    e.preventDefault();
    // the link carries the config as it is now, not as it was when the link was drawn
    if (go(hrefFor(page)) === false) location.href = a.href;
  });
  addEventListener("popstate", () => {
    const page = viewOf(new URL(location.href));
    if (page) { restoreQuery(page); void show(page); } else location.reload();
  });

  void show(viewOf(new URL(location.href)) ?? "fit.html");
}
