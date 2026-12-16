<script lang="ts">
  import { t } from "./core.ts";
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
</script>
<button type="button" class="btn" onclick={() => app.copyLink()}><Icon name="copy" />{t("Sao chép liên kết", "Copy link")}</button>
