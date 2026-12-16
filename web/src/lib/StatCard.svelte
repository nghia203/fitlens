<!-- Stat card: label with icon or dot, big number (tweens), sub line. A button when onclick is given. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { tw } from "./tween.ts";
  let { label, ic = null, value, sub, dot, color, onclick, mono = false, sel = false }:
    { label: string; ic?: string | null; value: string; sub: string; dot?: string; color?: string; onclick?: () => void; mono?: boolean; sel?: boolean } = $props();
</script>
{#snippet body()}
  <div class="stat-label">{#if dot}<span class="dot {dot}"></span>{:else if ic}<Icon name={ic} size={14} />{/if}{label}</div>
  <div class="stat-value {color ? `c-${color}` : ''}" use:tw={value}></div>
  <div class="stat-sub" class:mono>{sub}</div>
{/snippet}
{#if onclick}<button type="button" class="card stat" class:sel {onclick} data-inspect="1">{@render body()}</button>
{:else}<div class="card stat">{@render body()}</div>{/if}
