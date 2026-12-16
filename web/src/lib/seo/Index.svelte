<!-- The catalogue: every model × card at the default quant and 32K, each cell linking to its page. -->
<script lang="ts">
  import Shell from "./Shell.svelte";
  import { seo, type IndexPage } from "#lib/vm.ts";
  let { p }: { p: IndexPage } = $props();
  const t = $derived(seo.T[p.head.lang]);
</script>

<Shell head={p.head}>
  <h1>{p.head.title}</h1>
  <p class="seo-answer">{p.lead}</p>
  <div class="seo-table"><table>
    <tbody>
      <tr><th scope="col">{t.model}</th>{#each p.columns as c (c.name)}<th scope="col">{c.name}<br /><span class="t-caption c-tertiary">{c.gb}</span></th>{/each}</tr>
      {#each p.rows as r (r.model)}
        <tr><th scope="row">{r.model}</th>{#each r.cells as c (c.href)}<td class="v {c.cls}"><a href={c.href}>{c.word}</a></td>{/each}</tr>
      {/each}
    </tbody>
  </table></div>
  <p class="t-small c-tertiary">{p.foot[0]}<a href={p.head.lang === "en" ? "/en/fit.html" : "/fit.html"}>{p.foot[1]}</a>{p.foot[2]}</p>
</Shell>
