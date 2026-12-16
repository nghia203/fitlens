<!-- Popover under its field (a bottom sheet on phones, site.css). Closes on a pointer outside it and its anchor, and on Escape. -->
<script lang="ts">
  import type { Snippet } from "svelte";
  let { anchor, onclose, children }: { anchor: HTMLElement | undefined; onclose: (refocus: boolean) => void; children: Snippet } = $props();
  let box: HTMLDivElement;
  let right = $state(false);
  $effect(() => {
    if (box.getBoundingClientRect().right > innerWidth - 8) right = true;
    const outside = (e: Event) => { if (!box.contains(e.target as Node) && !anchor?.contains(e.target as Node)) onclose(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onclose(true); } };
    const t = setTimeout(() => { document.addEventListener("pointerdown", outside, true); document.addEventListener("keydown", esc, true); });
    return () => { clearTimeout(t); document.removeEventListener("pointerdown", outside, true); document.removeEventListener("keydown", esc, true); };
  });
</script>
<div class="scrim m-only" aria-hidden="true" onclick={() => onclose(false)}></div>
<div class="pop" class:right bind:this={box}>{@render children()}</div>
