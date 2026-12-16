<script lang="ts">
  import Icon from "./Icon.svelte";
  import { vcls, verdictLabel, type Verdict } from "./core.ts";
  let { v }: { v: Verdict | string } = $props();
  const ICON = { fits: "check", tight: "equal-approximately", nofit: "x" } as const;
</script>
<span class="badge {vcls(v)}"><Icon name={ICON[vcls(v)]} size={12} />{verdictLabel(v)}</span>
