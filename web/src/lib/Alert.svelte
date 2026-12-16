<!-- Error card (with an optional retry) or the model's data warning. -->
<script lang="ts">
  import { t } from "./core.ts";
  import Icon from "./Icon.svelte";
  let { msg, kind = "error", retry }: { msg: string; kind?: "error" | "warn"; retry?: () => void } = $props();
</script>
<div class="alert" class:error={kind === "error"} role="alert"><Icon name="triangle-alert" /><span class:grow={kind === "error"}>{msg}</span>
  {#if retry}<button type="button" class="btn s" onclick={retry}>{t("Thử lại", "Retry")}</button>{/if}</div>
