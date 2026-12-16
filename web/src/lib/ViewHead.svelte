<!-- h1 + the line under it, and the view's buttons on the right. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  import { DESC, PAGES } from "./core.ts";
  let { page, children }: { page: string; children?: Snippet } = $props();
</script>
<div class="view-head">
  <div><h1 class="t-h2" id="title">{PAGES().find((p) => p[0] === page)?.[1]}</h1><p>{DESC()[page] ?? ""}</p></div>
  <div class="actions" id="actions">{@render children?.()}</div>
</div>
