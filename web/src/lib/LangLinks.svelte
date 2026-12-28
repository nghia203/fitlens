<!-- Canonical url and both languages of a page of the app, for search engines (English is the default, as on the search pages).
     The canonical has no query: /fit.html?model=…, /fit and the like are the same page to an index. -->
<script lang="ts">
  import { lang, path } from "./core.ts";
  import { seo } from "./vm.ts";
  let { page }: { page: string } = $props();
</script>
<link rel="canonical" href="{seo.SITE}{path(page, lang())}" />
<link rel="alternate" hreflang="vi" href="{seo.SITE}{path(page, 'vi')}" />
<link rel="alternate" hreflang="en" href="{seo.SITE}{path(page, 'en')}" />
<link rel="alternate" hreflang="x-default" href="{seo.SITE}{path(page, 'en')}" />
