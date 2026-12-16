<!-- App shell of the eight views: top bar with ⌘K, sidebar in three groups with the data card, the view's config bar, the Inspector,
     toast and the phone tab bar. Views render only once data.json is in; before that the prerendered page shows the head and skeletons. -->
<script lang="ts">
  import { onNavigate } from "$app/navigation";
  import { page } from "$app/state";
  import Icon from "#lib/Icon.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import ConfigBar from "#lib/ConfigBar.svelte";
  import Inspector from "#lib/Inspector.svelte";
  import Palette from "#lib/Palette.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import Alert from "#lib/Alert.svelte";
  import { app } from "#lib/app.svelte.ts";
  import { GITHUB, GROUPS, lang, METHOD, pageOf, PAGES, path, t } from "#lib/core.ts";
  import LangLinks from "#lib/LangLinks.svelte";
  import { META } from "#lib/meta.ts";

  let { children } = $props();
  const here = $derived(pageOf(page.url.pathname));
  const other = lang() === "en" ? "vi" : "en";
  const row = (p: string) => PAGES().find((x) => x[0] === p);
  const TABS: [string, string, string][] = [["fit.html", "gauge", t("Kiểm tra", "Check")], ["find.html", "search", t("Tìm model", "Find")], ["curve.html", "trending-up", "Context"], ["matrix.html", "grid-3x3", "Quant"]];

  $effect.pre(() => { if (app.data) app.clamp(); });

  // Between views: a cross-fade of the view only; the names exist only while it runs (site.css .vt rules), so they never make a
  // stacking context that would cover a dropdown.
  let running = 0;
  onNavigate((nav) => {
    if (nav.from?.route.id === nav.to?.route.id || !nav.to?.route.id?.startsWith("/(app)") || !document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    return new Promise<void>((resolve) => {
      document.documentElement.classList.add("vt");
      running++;
      const vt = document.startViewTransition(async () => { resolve(); await nav.complete; });
      vt.ready.catch(() => {});
      const over = () => { if (--running === 0) document.documentElement.classList.remove("vt"); };
      vt.finished.then(over, over);
    });
  });

  const dataCard = $derived.by(() => {
    const d = app.data;
    if (!d) return null;
    let newest = "";
    for (const r of [...d.models, ...d.hardware]) for (const f of Object.values(r.fields)) for (const s of f.sources ?? []) if (s.retrieved_at > newest) newest = s.retrieved_at;
    const e = d.relErr.value, pct = typeof e === "number" ? e : e.weights;
    return { date: newest ? t(newest.slice(0, 10).split("-").reverse().join("/"), newest.slice(0, 10)) : "", nums: [[d.models.length, t("model", "models")], [d.hardware.length, t("phần cứng", "hardware")], [`±${Math.round(pct * 100)}%`, t("sai số", "error")]] };
  });

  $effect(() => { document.body.classList.toggle("nav-sheet", app.navSheet); if (app.navSheet) (document.querySelector(".sidebar [aria-current]") as HTMLElement | null)?.focus(); });
  // A .gguf dropped anywhere on the app: read its header (see GgufButton).
  function drop(e: DragEvent) {
    const files = [...(e.dataTransfer?.files ?? [])].filter((f) => /\.gguf$/i.test(f.name));
    if (!files.length || !app.data) return;
    e.preventDefault();
    app.openGguf(files).catch((err: Error) => app.toast(`${t("Không đọc được file", "Could not read the file")}: ${err.message}`));
  }
  function keydown(e: KeyboardEvent) {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test((e.target as HTMLElement).tagName);
    if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) { e.preventDefault(); app.palette = true; }
    else if (e.key === "/" && !typing && !app.palette) { e.preventDefault(); app.palette = true; }
    else if (e.key === "Escape" && !app.palette && !document.querySelector(".pop")) {
      if (app.cfgSheet) app.cfgSheet = false;
      else if (app.navSheet) app.navSheet = false;
      else app.closeInspector();
    }
  }
  // Narrow screens: the Inspector is an overlay, a tap outside it closes it.
  function pointerdown(e: PointerEvent) {
    if (innerWidth < 1280 && app.insp && !(e.target as Element).closest?.(".inspector, [data-inspect], .pop, .palette")) app.closeInspector();
  }
</script>

<svelte:window onkeydown={keydown} onpointerdown={pointerdown} ondragover={(e) => { if (e.dataTransfer?.types.includes("Files")) e.preventDefault(); }} ondrop={drop} />
<svelte:head>
  <title>FitLens — {row(here)?.[1] ?? "FitLens"}</title>
  <meta name="description" content={META()[here] ?? ""} />
  <LangLinks page={here} />
</svelte:head>

<header class="topbar">
  <div class="brand"><a class="logo" href={app.data ? app.hrefFor("index.html") : path("index.html")} aria-label={t("FitLens, về trang chủ", "FitLens home")}><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a></div>
  <div class="m-title">{row(here)?.[2] ?? ""}</div>
  <button type="button" class="cmd" aria-label={t("Tìm hoặc hỏi (Ctrl K)", "Search or ask (Ctrl K)")} onclick={() => (app.palette = true)}><Icon name="search" /><span>{t("Tìm model, phần cứng — hoặc hỏi “Gemma 4 31B trên 4090?”", "Search models, hardware — or ask “Gemma 4 31B on 4090?”")}</span><span class="kbd">⌘</span><span class="kbd">K</span></button>
  <div class="end">
    <span><Segmented sans small label={t("Đơn vị bộ nhớ", "Memory unit")} items={[{ id: "GB", label: "GB", title: "10⁹ byte" }, { id: "GiB", label: "GiB", title: "2³⁰ byte" }]} value={app.unit} onpick={(u) => (app.unit = u as "GB" | "GiB")} /></span>
    <button type="button" class="btn" onclick={() => app.copyLink()}><Icon name="link" />{t("Chia sẻ", "Share")}</button>
    <a class="btn ghost" href={path(here, other)} hreflang={other} lang={other} data-sveltekit-reload>{other === "en" ? "English" : "Tiếng Việt"}</a>
    <a class="btn ghost" href={GITHUB}>GitHub<Icon name="arrow-up-right" /></a>
    <span class="m-only"><button type="button" class="btn ghost icon" title={t("Tìm hoặc hỏi", "Search or ask")} aria-label={t("Tìm hoặc hỏi", "Search or ask")} onclick={() => (app.palette = true)}><Icon name="search" /></button></span>
    <span class="m-only"><button type="button" class="btn ghost icon" title={t("Sao chép liên kết", "Copy link")} aria-label={t("Sao chép liên kết", "Copy link")} onclick={() => app.copyLink()}><Icon name="link" /></button></span>
  </div>
</header>

<aside class="sidebar">
  <nav class="nav" aria-label={t("Các view", "Views")}>
    {#each GROUPS() as [g, pages] (g)}
      <div class="nav-sec"><span class="nav-group">{g}</span>
        {#each pages as p (p)}
          <a class="nav-item" href={app.data ? app.hrefFor(p) : path(p)} title={row(p)?.[1]} aria-current={p === here ? "page" : undefined}><Icon name={row(p)?.[3] ?? "gauge"} /><span>{row(p)?.[2]}</span></a>
        {/each}
      </div>
    {/each}
  </nav>
  <div style="display:flex;flex-direction:column;gap:12px">
    <div class="card raised data-card">
      {#if dataCard}
        <div class="row" style="gap:8px"><Icon name="database" size={14} /><span class="t-caption c-secondary">{t("Dữ liệu", "Data")}{dataCard.date ? ` · ${dataCard.date}` : ""}</span></div>
        <div class="nums">{#each dataCard.nums as [n, l] (l)}<div><b>{n}</b><span>{l}</span></div>{/each}</div>
        <a class="t-caption" href={METHOD} style="display:inline-flex;gap:4px;align-items:center">{t("Phương pháp & nguồn", "Method & sources")}<Icon name="arrow-right" size={12} /></a>
      {/if}
    </div>
    <div class="side-foot"><a class="m-only" href={path(here, other)} hreflang={other} lang={other} data-sveltekit-reload style="color:inherit">{other === "en" ? "English" : "Tiếng Việt"}</a><span>{t("Mã nguồn mở", "Open source")}</span><a href={GITHUB} style="color:inherit">GitHub</a></div>
  </div>
</aside>

<main class="main">
  {#if app.data && app.bar}<ConfigBar s={app.bar} />{:else if !app.data}<div class="configbar" id="configbar"></div>{/if}
  <div class="body">
    <div class="view" id="view">
      {#if app.error}<ViewHead page={here} /><Alert msg="{t('Không tải được dữ liệu', 'Could not load the data')}: {app.error}" retry={() => location.reload()} />
      {:else if app.data}{#key app.data}{@render children()}{/key}
      {:else}<ViewHead page={here} /><div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>{/if}
    </div>
    <Inspector />
  </div>
</main>

<nav class="tabbar" aria-label={t("Các view", "Views")}>
  {#each TABS as [p, ic, l] (p)}<a href={app.data ? app.hrefFor(p) : path(p)} aria-current={p === here ? "page" : undefined}><Icon name={ic} size={22} />{l}</a>{/each}
  <button type="button" aria-label={t("Các view khác", "More views")} aria-current={TABS.some(([t]) => t === here) ? undefined : "page"} onclick={() => (app.navSheet = !app.navSheet)}><Icon name="menu" size={22} />{t("Thêm", "More")}</button>
</nav>
{#if app.navSheet}<div class="scrim nav-scrim" aria-hidden="true" onclick={() => (app.navSheet = false)}></div>{/if}
{#if app.palette}<Palette />{/if}
{#if app.toastMsg}<div class="toast" role="status"><Icon name="check" />{app.toastMsg}</div>{/if}
