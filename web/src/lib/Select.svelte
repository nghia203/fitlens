<script lang="ts">
  import Icon from "./Icon.svelte";
  let { items, value, onpick, label, disabled = false, title }: { items: { id: string; label: string }[]; value: string; onpick: (v: string) => void; label: string; disabled?: boolean; title?: string } = $props();
</script>
<div class="select">
  <select aria-label={label} {disabled} {title} {value} onchange={(e) => onpick(e.currentTarget.value)}>
    {#each items as o (o.id)}<option value={o.id} selected={o.id === value}>{o.label}</option>{/each}
  </select><Icon name="chevron-down" size={14} />
</div>
