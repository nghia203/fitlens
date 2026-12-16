<!-- Log2 scale from 4K to the model's max_context (up to 16M), steps by powers of two; commits on release like the current site. -->
<script lang="ts">
  import { ctxLabel, t } from "./core.ts";
  let { value, max, onpick }: { value: number; max: number; onpick: (n: number) => void } = $props();
  const hi = $derived(Math.max(12, Math.min(24, Math.floor(Math.log2(max || 262144)))));
  let pos = $state(15);
  $effect.pre(() => { pos = Math.min(hi, Math.max(12, Math.round(Math.log2(value)))); });
</script>
<div class="ctx-slider">
  <input type="range" min="12" max={hi} step="1" bind:value={pos} aria-label="Context" aria-valuetext="{ctxLabel(2 ** pos)} {t('token', 'tokens')}"
    style="--fill:{((pos - 12) / Math.max(1, hi - 12)) * 100}%" onchange={() => onpick(2 ** pos)} />
  <div class="ticks">{#each [12, 14, 16, 18, 20, 22, 24].filter((k) => k <= hi) as k (k)}<span>{ctxLabel(2 ** k)}</span>{/each}</div>
</div>
