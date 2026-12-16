<script lang="ts">
  import Index from "#lib/seo/Index.svelte";
  let { data } = $props();
</script>
<Index p={data.p} />
