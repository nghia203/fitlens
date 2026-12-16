<script lang="ts">
  import Pair from "#lib/seo/Pair.svelte";
  let { data } = $props();
</script>
<Pair p={data.p} />
