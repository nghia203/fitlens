<script lang="ts">
  import { t } from "./core.ts";
  import Alert from "./Alert.svelte";
  import { app } from "./app.svelte.ts";
  let { model }: { model: string } = $props();
  const w = $derived(app.data?.models.find((m) => m.id === model)?.warning);
</script>
{#if w}<Alert kind="warn" msg={t(`Cảnh báo dữ liệu: ${w}`, `Data warning: ${w}`)} />{/if}
