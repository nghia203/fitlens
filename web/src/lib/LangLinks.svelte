<!-- Both languages of a page of the app, for search engines (English is the default, as on the search pages). -->
<script lang="ts">
  import { path } from "./core.ts";
  import { seo } from "./vm.ts";
  let { page }: { page: string } = $props();
</script>
<link rel="alternate" hreflang="vi" href="{seo.SITE}{path(page, 'vi')}" />
<link rel="alternate" hreflang="en" href="{seo.SITE}{path(page, 'en')}" />
<link rel="alternate" hreflang="x-default" href="{seo.SITE}{path(page, 'en')}" />
