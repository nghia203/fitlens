<script lang="ts">
  let { items, value, onpick, label = "", sans = false, small = false }:
    { items: { id: string; label: string; title?: string }[]; value: string; onpick: (id: string) => void; label?: string; sans?: boolean; small?: boolean } = $props();
  let box: HTMLDivElement;
  function key(e: KeyboardEvent) {
    const d = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!d) return;
    e.preventDefault();
    const j = (items.findIndex((x) => x.id === value) + d + items.length) % items.length;
    onpick(items[j].id);
    queueMicrotask(() => (box.querySelectorAll("button")[j] as HTMLButtonElement).focus());
  }
</script>
<div class="seg" class:sans class:s={small} role="radiogroup" aria-label={label} tabindex="-1" bind:this={box} onkeydown={key}>
  {#each items as it (it.id)}
    <button type="button" role="radio" title={it.title} aria-checked={it.id === value} tabindex={it.id === value ? 0 : -1} onclick={() => onpick(it.id)}>{it.label}</button>
  {/each}
</div>
