<!-- App shell of the eight views: top bar with ⌘K, sidebar in three groups with the data card, the view's config bar, the Inspector,
     toast and the phone tab bar. Views render only once data.json is in; before that the prerendered page shows the head and skeletons. -->
<script lang="ts">
  import { onMount } from "svelte";
  import { afterNavigate, onNavigate, replaceState } from "$app/navigation";
  import { page } from "$app/state";
  import Icon from "#lib/Icon.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import ConfigBar from "#lib/ConfigBar.svelte";
  import Inspector from "#lib/Inspector.svelte";
  import Palette from "#lib/Palette.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import Alert from "#lib/Alert.svelte";
  import { app } from "#lib/app.svelte.ts";
  import { GITHUB, GROUPS, METHOD, PAGES } from "#lib/core.ts";
  import { META } from "#lib/meta.ts";

  let { children } = $props();
  const here = $derived(page.url.pathname.replace(/^\//, "") || "index.html");
  const row = (p: string) => PAGES.find((x) => x[0] === p);
  const TABS: [string, string, string][] = [["fit.html", "gauge", "Kiểm tra"], ["curve.html", "trending-up", "Context"], ["matrix.html", "grid-3x3", "Quant"], ["compare.html", "columns-2", "So sánh"]];

  // The address bar stays clean: a query that came with the link is read, then dropped; the config lives in sessionStorage (app.svelte.ts).
  const clean = () => { if (location.search) replaceState(location.pathname + location.hash, page.state); };
  onMount(async () => { await app.load(); clean(); });
  $effect(() => { app.save(); });
  $effect.pre(() => { if (app.data) app.clamp(); });
  afterNavigate(({ type }) => { if (type !== "enter") clean(); });

  // Leaving a view drops what it left on the shell; a link's query is read before the new view draws. The cross-fade names exist only
  // while it runs (site.css .vt rules), so they never make a stacking context that would cover a dropdown.
  let running = 0;
  onNavigate((nav) => {
    if (nav.from?.route.id !== nav.to?.route.id) app.leaveView();
    app.arrive(nav.to?.url.search ?? "");
    if (nav.from?.route.id === nav.to?.route.id || !document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    return new Promise<void>((resolve) => {
      document.documentElement.classList.add("vt");
      running++;
      const t = document.startViewTransition(async () => { resolve(); await nav.complete; });
      t.ready.catch(() => {});
      const over = () => { if (--running === 0) document.documentElement.classList.remove("vt"); };
      t.finished.then(over, over);
    });
  });

  const dataCard = $derived.by(() => {
    const d = app.data;
    if (!d) return null;
    let newest = "";
    for (const r of [...d.models, ...d.hardware]) for (const f of Object.values(r.fields)) for (const s of f.sources ?? []) if (s.retrieved_at > newest) newest = s.retrieved_at;
    const e = d.relErr.value, pct = typeof e === "number" ? e : e.weights;
    return { date: newest ? newest.slice(0, 10).split("-").reverse().join("/") : "", nums: [[d.models.length, "model"], [d.hardware.length, "phần cứng"], [`±${Math.round(pct * 100)}%`, "sai số"]] };
  });

  $effect(() => { document.body.classList.toggle("nav-sheet", app.navSheet); if (app.navSheet) (document.querySelector(".sidebar [aria-current]") as HTMLElement | null)?.focus(); });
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

<svelte:window onkeydown={keydown} onpointerdown={pointerdown} />
<svelte:head>
  <title>FitLens — {row(here)?.[1] ?? "FitLens"}</title>
  <meta name="description" content={META[here] ?? ""} />
</svelte:head>

<header class="topbar">
  <div class="brand"><a class="logo" href={app.data ? app.hrefFor("index.html") : "/"} aria-label="FitLens, về trang chủ"><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a></div>
  <div class="m-title">{row(here)?.[2] ?? ""}</div>
  <button type="button" class="cmd" aria-label="Tìm hoặc hỏi (Ctrl K)" onclick={() => (app.palette = true)}><Icon name="search" /><span>Tìm model, phần cứng — hoặc hỏi “Gemma 4 31B trên 4090?”</span><span class="kbd">⌘</span><span class="kbd">K</span></button>
  <div class="end">
    <span><Segmented sans small label="Đơn vị bộ nhớ" items={[{ id: "GB", label: "GB", title: "10⁹ byte" }, { id: "GiB", label: "GiB", title: "2³⁰ byte" }]} value={app.unit} onpick={(u) => (app.unit = u as "GB" | "GiB")} /></span>
    <button type="button" class="btn" onclick={() => app.copyLink()}><Icon name="link" />Chia sẻ</button>
    <a class="btn ghost" href={GITHUB}>GitHub<Icon name="arrow-up-right" /></a>
    <span class="m-only"><button type="button" class="btn ghost icon" title="Tìm hoặc hỏi" aria-label="Tìm hoặc hỏi" onclick={() => (app.palette = true)}><Icon name="search" /></button></span>
    <span class="m-only"><button type="button" class="btn ghost icon" title="Sao chép liên kết" aria-label="Sao chép liên kết" onclick={() => app.copyLink()}><Icon name="link" /></button></span>
  </div>
</header>

<aside class="sidebar">
  <nav class="nav" aria-label="Các view">
    {#each GROUPS as [g, pages] (g)}
      <div class="nav-sec"><span class="nav-group">{g}</span>
        {#each pages as p (p)}
          <a class="nav-item" href={app.data ? app.hrefFor(p) : `/${p}`} title={row(p)?.[1]} aria-current={p === here ? "page" : undefined}><Icon name={row(p)?.[3] ?? "gauge"} /><span>{row(p)?.[2]}</span></a>
        {/each}
      </div>
    {/each}
  </nav>
  <div style="display:flex;flex-direction:column;gap:12px">
    <div class="card raised data-card">
      {#if dataCard}
        <div class="row" style="gap:8px"><Icon name="database" size={14} /><span class="t-caption c-secondary">Dữ liệu{dataCard.date ? ` · ${dataCard.date}` : ""}</span></div>
        <div class="nums">{#each dataCard.nums as [n, l] (l)}<div><b>{n}</b><span>{l}</span></div>{/each}</div>
        <a class="t-caption" href={METHOD} style="display:inline-flex;gap:4px;align-items:center">Phương pháp & nguồn<Icon name="arrow-right" size={12} /></a>
      {/if}
    </div>
    <div class="side-foot"><span>Mã nguồn mở</span><a href={GITHUB} style="color:inherit">GitHub</a></div>
  </div>
</aside>

<main class="main">
  {#if app.data && app.bar}<ConfigBar s={app.bar} />{:else if !app.data}<div class="configbar" id="configbar"></div>{/if}
  <div class="body">
    <div class="view" id="view">
      {#if app.error}<ViewHead page={here} /><Alert msg="Không tải được dữ liệu: {app.error}" retry={() => location.reload()} />
      {:else if app.data}{@render children()}
      {:else}<ViewHead page={here} /><div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>{/if}
    </div>
    <Inspector />
  </div>
</main>

<nav class="tabbar" aria-label="Các view">
  {#each TABS as [p, ic, l] (p)}<a href={app.data ? app.hrefFor(p) : `/${p}`} aria-current={p === here ? "page" : undefined}><Icon name={ic} size={22} />{l}</a>{/each}
  <button type="button" aria-label="Các view khác" aria-current={TABS.some(([t]) => t === here) ? undefined : "page"} onclick={() => (app.navSheet = !app.navSheet)}><Icon name="menu" size={22} />Thêm</button>
</nav>
{#if app.navSheet}<div class="scrim nav-scrim" aria-hidden="true" onclick={() => (app.navSheet = false)}></div>{/if}
{#if app.palette}<Palette />{/if}
{#if app.toastMsg}<div class="toast" role="status"><Icon name="check" />{app.toastMsg}</div>{/if}
