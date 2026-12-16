<script lang="ts">
  import { page } from "$app/state";
</script>
<div class="alert error" role="alert"><span class="grow">{page.status}: {page.error?.message}</span></div>
