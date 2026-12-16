<script lang="ts">
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
</script>
<button type="button" class="btn" onclick={() => app.copyLink()}><Icon name="copy" />Sao chép liên kết</button>
