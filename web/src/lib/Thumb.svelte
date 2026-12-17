<!-- The small pictures of the eight views on the home page (illustrations, not data). -->
<script lang="ts">
  let { kind, w, h }: { kind: string; w: number; h: number } = $props();
  const V = (n: string) => `var(--${n})`;
  const curve = $derived(Array.from({ length: 21 }, (_, i) => { const x = (i / 20) * w; return `${x.toFixed(0)},${(h - 18 - (x / w) ** 3 * (h - 24)).toFixed(0)}`; }).join(" "));
  const roof = $derived(Array.from({ length: 21 }, (_, i) => { const x = (i / 20) * w; return `${x.toFixed(0)},${(30 + (x / w) ** 2 * 40).toFixed(0)}`; }).join(" "));
  const KS = ["status-fits", "status-fits", "status-tight", "status-nofit"], CS = ["data-kv", "data-kv-2", "data-kv-3"];
</script>
<svg viewBox="0 0 {w} {h}" width="100%" height={h} preserveAspectRatio="xMidYMid meet">
  {#if kind === "fit.html"}
    <rect x="0" y={h / 2 - 14} width={w} height="28" rx="7" fill={V("data-free")} stroke={V("border-default")} />
    <rect x="0" y={h / 2 - 14} width={w * 0.56} height="28" rx="7" fill={V("data-weights")} />
    <rect x={w * 0.55} y={h / 2 - 14} width={w * 0.14} height="28" fill={V("data-kv")} />
    <rect x={w * 0.78} y={h / 2 - 24} width="2" height="48" fill={V("data-capacity")} />
  {:else if kind === "find.html"}
    {#each [[0.42, 0.1, "status-fits"], [0.5, 0.14, "status-fits"], [0.62, 0.12, "status-tight"]] as [a, b, st], i (i)}
      <circle cx="8" cy={14 + i * 26} r="6" fill={V(st as string)} fill-opacity="0.35" stroke={V(st as string)} />
      <rect x="24" y={9 + i * 26} width={w * 0.3} height="10" rx="3" fill={V("text-tertiary")} fill-opacity="0.35" />
      <rect x={w * 0.42} y={9 + i * 26} width={w * 0.5} height="10" rx="5" fill={V("data-free")} />
      <rect x={w * 0.42} y={9 + i * 26} width={w * 0.5 * (a as number)} height="10" rx="5" fill={V("data-weights")} />
      <rect x={w * 0.42 + w * 0.5 * (a as number)} y={9 + i * 26} width={w * 0.5 * (b as number)} height="10" fill={V("data-kv")} />
    {/each}
    <rect x={w * 0.42 + w * 0.5 * 0.7} y="2" width="2" height={h - 12} fill={V("data-capacity")} />
  {:else if kind === "curve.html"}
    <line x1="0" x2={w} y1="26" y2="26" stroke={V("text-tertiary")} stroke-width="1.5" /><polyline points={curve} fill="none" stroke={V("data-kv")} stroke-width="2.5" />
    <circle cx={w * 0.83} cy="26" r="4.5" fill={V("data-capacity")} />
  {:else if kind === "layers.html"}
    {#each Array.from({ length: 20 }, (_, i) => i) as i (i)}{@const bh = i % 6 === 5 ? 58 : 30}<rect x={i * (w / 20)} y={h - 14 - bh} width={w / 20 - 3} height={bh} rx="2" fill={V(i % 6 === 5 ? "data-kv" : "data-weights")} />{/each}
  {:else if kind === "gpugrid.html"}
    {#each [0.8, 0.8, 0.45] as f, i (i)}
      <rect x={i * (w / 3) + 6} y="6" width={w / 3 - 12} height={h - 12} rx="6" fill="none" stroke={V("border-strong")} stroke-width="1.5" />
      <rect x={i * (w / 3) + 11} y={h - 11 - (h - 22) * f} width={w / 3 - 22} height={(h - 22) * f} rx="3" fill={V("data-weights")} />
    {/each}
  {:else if kind === "matrix.html"}
    {#each [0, 1, 2] as row (row)}{#each [0, 1, 2, 3, 4, 5] as c (c)}{@const t = KS[Math.min(3, Math.floor((c + row) / 2))]}
      <rect x={c * (w / 6) + 2} y={row * 28 + 2} width={w / 6 - 6} height="24" rx="5" fill={V(t)} fill-opacity="0.22" stroke={V(t)} stroke-opacity="0.6" />{/each}{/each}
  {:else if kind === "serve.html"}
    {#each Array.from({ length: 60 }, (_, i) => i) as i (i)}
      <rect x={(i % 15) * (w / 15) + 1} y={Math.floor(i / 15) * 21 + 2} width={w / 15 - 4} height="16" rx="4" fill={i < 46 ? V(CS[Math.floor(i / 7) % 3]) : "none"} stroke={i < 46 ? undefined : V("border-strong")} />
    {/each}
  {:else if kind === "roofline.html"}
    <line x1="0" x2={w} y1="14" y2="36" stroke={V("text-tertiary")} stroke-width="1.5" stroke-dasharray="8 6" /><polyline points={roof} fill="none" stroke={V("data-weights")} stroke-width="2.5" />
  {:else}
    {#each [[0.55, 0.12], [0.55, 0.12], [0.48, 0.08]] as [a, b], i (i)}
      <rect x="0" y={8 + i * 26} width={w} height="18" rx="5" fill={V("data-free")} /><rect x="0" y={8 + i * 26} width={w * a} height="18" rx="5" fill={V("data-weights")} />
      <rect x={w * a} y={8 + i * 26} width={w * b} height="18" fill={V("data-kv")} />
    {/each}
    <rect x={w * 0.72} y="2" width="2" height={h - 4} fill={V("data-capacity")} />
  {/if}
</svg>
