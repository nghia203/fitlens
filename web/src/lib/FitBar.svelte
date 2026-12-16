<!-- Port of ui/src/kit.ts fitBar: track scaled to a round capacity, capacity line + label, lo–hi band below. Labels follow the drawn width. -->
<script lang="ts">
  import { fmt, niceScale, num1, rangeGB, type Unit } from "./core.ts";
  type Seg = { part: string; label: string; from: number; to: number };
  let { segments, capacity, band, unit, capLabel }: { segments: Seg[]; capacity: number; band: { low: number; typical: number; high: number }; unit: Unit; capLabel: string } = $props();
  const H = 56, top = 24;
  const S = $derived(niceScale(Math.max(capacity, band.high), unit));
  const pc = (b: number) => `${Math.min(100, (b / S) * 100)}%`;
  const capX = $derived((capacity / S) * 100);
  let w = $state(0);
</script>
<div class="fitbar" role="img" aria-label="{capLabel}. Cần {rangeGB(band, unit)}." style="height:{top + H + 36}px;margin-top:28px">
  <div class="fb-cap-label" style={capX > 55 ? `right:calc(${100 - capX}% + 8px);text-align:right` : `left:${capX}%;margin-left:8px`}>{capLabel}</div>
  <div class="fb-track" style="top:{top}px;height:{H}px" bind:clientWidth={w}>
    {#each segments.filter((s) => s.to > s.from) as s (s.part)}
      {@const px = ((s.to - s.from) / S) * w}
      <div class="fb-seg {s.part}" style="left:{pc(s.from)};width:{pc(s.to - s.from)}" title="{s.label}: {fmt(s.to - s.from, unit)}">
        {#if px > 150}<span class="fb-seg-label">{s.label}</span><span class="fb-seg-val">{num1(s.to - s.from, unit)} {unit}</span>
        {:else if px > 64}<span class="fb-seg-val">{num1(s.to - s.from, unit)}</span>{/if}
      </div>
    {/each}
  </div>
  <div class="fb-cap" style="left:calc({pc(capacity)} - 1px);top:{top - 6}px;height:{H + 12}px"></div>
  <div class="fb-band" style="left:{pc(band.low)};width:{pc(Math.min(band.high, S) - band.low)};top:{top + H + 8}px"></div>
  <span class="fb-band-label" style="left:{pc(band.low)};top:{top + H + 20}px">dải {rangeGB(band, unit)}</span>
</div>
