<script lang="ts">
  import Alert from "./Alert.svelte";
  import { app } from "./app.svelte.ts";
  let { model }: { model: string } = $props();
  const w = $derived(app.data?.models.find((m) => m.id === model)?.warning);
</script>
{#if w}<Alert kind="warn" msg="Cảnh báo dữ liệu: {w}" />{/if}
