<script lang="ts">
  import { ICONS } from "./core.ts";
  let { name, size = 16, cls = "" }: { name: string; size?: number; cls?: string } = $props();
</script>
<!-- ICONS is a constant map in the source, never user input -->
<svg class="i {cls}" width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">{@html ICONS[name] ?? ""}</svg>
