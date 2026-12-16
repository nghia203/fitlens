<script lang="ts">
  import Icon from "./Icon.svelte";
  import { vcls, type Verdict } from "./core.ts";
  let { v, large = false }: { v: Verdict | string; large?: boolean } = $props();
  const ICON = { fits: "check", tight: "equal-approximately", nofit: "x" } as const;
</script>
<span class="verdict-icon {vcls(v)}" class:l={large} aria-hidden="true"><Icon name={ICON[vcls(v)]} size={20} /></span>
