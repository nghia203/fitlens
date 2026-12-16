<!-- Head and top bar of a search-engine page: canonical url, hreflang to the same page in the other language, share image. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  import type { Head } from "#lib/vm.ts";
  import { seo } from "#lib/vm.ts";
  let { head, children }: { head: Head; children: Snippet } = $props();
  const t = $derived(seo.T[head.lang]);
</script>

<svelte:head>
  <title>{head.title}</title>
  <meta name="description" content={head.desc} />
  <link rel="canonical" href={head.url} />
  {#each head.alternates as [l, u] (l)}<link rel="alternate" hreflang={l} href={u} />{/each}
  <meta property="og:type" content="website" /><meta property="og:title" content={head.title} /><meta property="og:description" content={head.desc} /><meta property="og:url" content={head.url} />
  <meta property="og:image" content="{seo.SITE}/og.png" /><meta name="twitter:card" content="summary_large_image" />
</svelte:head>

<header class="lp-nav"><div class="lp-in row">
  <a class="logo" href="/" aria-label={t.home}><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
  <nav class="lp-links" aria-label="Pages"><a href="/{seo.indexPath(head.lang)}">{t.navIndex}</a><a href={head.other.path} hreflang={head.other.lang} lang={head.other.lang}>{t.other}</a></nav>
  <span class="grow"></span>
  <a class="btn primary" href={head.lang === "en" ? "/en/fit.html" : "/fit.html"}>{t.open}</a>
</div></header>
<main class="seo">
  {@render children()}
</main>
