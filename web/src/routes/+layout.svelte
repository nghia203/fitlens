<script lang="ts">
  import { onMount } from "svelte";
  import { onNavigate, replaceState } from "$app/navigation";
  import { page } from "$app/state";
  import Icon from "#lib/Icon.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import ConfigBar from "#lib/ConfigBar.svelte";
  import { app } from "#lib/app.svelte.ts";
  import { GROUPS, PAGES } from "#lib/core.ts";

  let { children } = $props();
  // Ported so far; the other views still live on the current site.
  const READY = new Set(["fit.html", "curve.html"]);
  const here = $derived(page.url.pathname.replace(/^\//, ""));
  const row = (p: string) => PAGES.find((x) => x[0] === p)!;

  onMount(() => { void app.load(); });
  // The URL mirrors the config (shareable), without a navigation.
  $effect(() => { const q = app.query; if (app.data && location.search !== q) replaceState(q, {}); });

  // Cross-fade of the view only; names exist only while it runs (site.css .vt rules).
  let running = 0;
  onNavigate((nav) => {
    if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    return new Promise<void>((resolve) => {
      document.documentElement.classList.add("vt");
      running++;
      const t = document.startViewTransition(async () => { resolve(); await nav.complete; });
      t.ready.catch(() => {});
      const over = () => { if (--running === 0) document.documentElement.classList.remove("vt"); };
      t.finished.then(over, over);
    });
  });
  const TABS: [string, string, string][] = [["fit.html", "gauge", "Kiểm tra"], ["curve.html", "trending-up", "Context"], ["matrix.html", "grid-3x3", "Quant"], ["compare.html", "columns-2", "So sánh"]];
</script>

<header class="topbar">
  <div class="brand"><a class="logo" href="/" aria-label="FitLens, về trang chủ" data-sveltekit-reload><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a></div>
  <div class="m-title">{row(here)?.[2] ?? ""}</div>
  <button type="button" class="cmd" aria-label="Tìm hoặc hỏi (Ctrl K)" disabled title="Bản thử: chưa chuyển ⌘K"><Icon name="search" /><span>Tìm model, phần cứng — hoặc hỏi “Gemma 4 31B trên 4090?”</span><span class="kbd">⌘</span><span class="kbd">K</span></button>
  <div class="end">
    <Segmented sans small label="Đơn vị bộ nhớ" items={[{ id: "GB", label: "GB", title: "10⁹ byte" }, { id: "GiB", label: "GiB", title: "2³⁰ byte" }]} value={app.unit} onpick={(u) => (app.unit = u as "GB" | "GiB")} />
    <a class="btn ghost" href="https://github.com/nghia203/fitlens">GitHub<Icon name="arrow-up-right" /></a>
  </div>
</header>

<aside class="sidebar">
  <nav class="nav" aria-label="Các view">
    {#each GROUPS as [g, pages] (g)}
      <div class="nav-sec"><span class="nav-group">{g}</span>
        {#each pages as p (p)}
          {#if READY.has(p)}
            <a class="nav-item" href="/{p}{app.query}" title={row(p)[1]} aria-current={p === here ? "page" : undefined}><Icon name={row(p)[3]} /><span>{row(p)[2]}</span></a>
          {:else}
            <span class="nav-item" style="opacity:.4" title="Bản thử: view này chưa chuyển"><Icon name={row(p)[3]} /><span>{row(p)[2]}</span></span>
          {/if}
        {/each}
      </div>
    {/each}
  </nav>
  <div class="side-foot"><span>Bản thử SvelteKit</span></div>
</aside>

<main class="main">
  {#if app.data}<ConfigBar />{:else}<div class="configbar" id="configbar"></div>{/if}
  <div class="body"><div class="view" id="view">
    {#if app.error}<div class="alert error" role="alert"><Icon name="triangle-alert" /><span class="grow">{app.error}</span></div>
    {:else}{@render children()}{/if}
  </div></div>
</main>

<nav class="tabbar" aria-label="Các view">
  {#each TABS as [p, ic, l] (p)}
    {#if READY.has(p)}<a href="/{p}{app.query}" aria-current={p === here ? "page" : undefined}><Icon name={ic} size={22} />{l}</a>
    {:else}<span style="opacity:.4"><Icon name={ic} size={22} />{l}</span>{/if}
  {/each}
</nav>
