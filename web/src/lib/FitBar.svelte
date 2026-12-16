<!-- Port of the old kit.ts fitBar: track scaled to a round capacity, capacity line + label, lo–hi band (or an axis) below.
     A segment > 150 px shows name + value, 64–150 px the value only; segments are buttons when onpick is given. -->
<script lang="ts">
  import { fmt, gbNum, niceScale, num1, rangeGB, t, type Unit } from "./core.ts";
  type Seg = { part: string; label: string; from: number; to: number };
  let { segments, capacity, band, unit, capLabel, scale, height = 56, ticks = false, selected = null, onpick, showBand = true, style = "" }: {
    segments: Seg[]; capacity: number; band: { low: number; typical: number; high: number }; unit: Unit; capLabel: string; scale?: number; height?: number;
    ticks?: boolean; selected?: string | null; onpick?: (part: string) => void; showBand?: boolean; style?: string;
  } = $props();
  const top = 24;
  const S = $derived(scale ?? niceScale(Math.max(capacity, band.high), unit));
  const pc = (b: number) => `${Math.min(100, (b / S) * 100)}%`;
  const capX = $derived((capacity / S) * 100);
  let w = $state(0), lw = $state(0);
  // The range label starts under the band's low end; when that would run past the bar (a band near capacity, a narrow phone), it ends at the band's high end instead.
  const bandLabel = $derived((band.low / S) * w + lw > w ? `right:${100 - Math.min(100, (band.high / S) * 100)}%` : `left:${pc(band.low)}`);
</script>

{#snippet inner(s: Seg)}
  {@const px = ((s.to - s.from) / S) * w}
  {#if px > 150}<span class="fb-seg-label">{s.label}</span><span class="fb-seg-val">{num1(s.to - s.from, unit)} {unit}</span>
  {:else if px > 64}<span class="fb-seg-val">{num1(s.to - s.from, unit)}</span>{/if}
{/snippet}
<div class="fitbar" role="img" aria-label={t(`${capLabel}. Cần ${rangeGB(band, unit)}.`, `${capLabel}. Needs ${rangeGB(band, unit)}.`)} style="height:{top + height + (showBand ? 36 : ticks ? 24 : 4)}px;{style}">
  <div class="fb-cap-label" style={capX > 55 ? `right:calc(${100 - capX}% + 8px);margin-right:-1px;text-align:right` : `left:${capX}%;margin-left:8px`}>{capLabel}</div>
  <div class="fb-track" style="top:{top}px;height:{height}px" bind:clientWidth={w}>
    {#each segments.filter((s) => s.to > s.from) as s (s.part)}
      {@const st = `left:${pc(s.from)};width:${pc(s.to - s.from)}`}
      {#if onpick}<button type="button" class="fb-seg {s.part}" class:sel={selected === s.part} style={st} title="{s.label}: {fmt(s.to - s.from, unit)}"
          aria-label="{s.label}: {fmt(s.to - s.from, unit)}" onclick={() => onpick(s.part)}>{@render inner(s)}</button>
      {:else}<div class="fb-seg {s.part}" class:sel={selected === s.part} style={st} title="{s.label}: {fmt(s.to - s.from, unit)}">{@render inner(s)}</div>{/if}
    {/each}
  </div>
  <div class="fb-cap" style="left:calc({pc(capacity)} - 1px);top:{top - 6}px;height:{height + 12}px"></div>
  {#if showBand}
    <div class="fb-band" style="left:{pc(band.low)};width:{pc(Math.min(band.high, S) - band.low)};top:{top + height + 8}px"></div>
    <span class="fb-band-label" style="{bandLabel};top:{top + height + 20}px" bind:clientWidth={lw}>{t("dải", "range")} {rangeGB(band, unit)}</span>
  {:else if ticks}
    <div style="position:absolute;left:0;right:0;top:{top + height + 8}px;height:14px">
      {#each [0, 1, 2, 3, 4] as k (k)}<span class="fb-tick" style="left:{k * 25}%">{+((gbNum(S, unit) * k) / 4).toFixed(1)}</span>{/each}
    </div>
  {/if}
</div>
