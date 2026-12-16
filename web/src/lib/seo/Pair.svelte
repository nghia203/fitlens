<!-- One (model, card) page: the answer, the table by quant × context, links to the same model on other cards and other models on this card. -->
<script lang="ts">
  import Shell from "./Shell.svelte";
  import { seo, type PairPage } from "#lib/vm.ts";
  let { p }: { p: PairPage } = $props();
  const t = $derived(seo.T[p.head.lang]);
</script>

<Shell head={p.head}>
  <p class="t-overline c-accent">{p.overline}</p>
  <h1>{p.head.title}</h1>
  <p class="seo-answer"><span class="badge {p.verdict.cls}">{p.verdict.word}</span> {p.answer}</p>
  <div class="seo-cta"><a class="btn primary l" href={p.tune}>{t.tune}</a><a class="btn l" href={p.split}>{t.split}</a></div>
  {#if p.appNote}<p class="t-small c-tertiary">{p.appNote}</p>{/if}
  <h2>{p.tableHead}</h2>
  <div class="seo-table"><table>
    <tbody>
      <tr>{#each p.columns as c (c)}<th scope="col">{c}</th>{/each}</tr>
      {#each p.rows as r (r.quant)}
        <tr><th scope="row">{r.quant} <span class="t-caption c-tertiary">{r.bits}</span></th>
          {#each r.cells as c, i (i)}<td class="v {c.cls}" title={c.range}><b>{c.gb}</b><span>{c.word}</span></td>{/each}</tr>
      {/each}
    </tbody>
  </table></div>
  <p class="t-small c-tertiary">{p.note}</p>
  <h2>{p.otherCards}</h2>
  <p class="seo-links">{#each p.cardLinks as [href, name] (href)}<a {href}>{name}</a>{/each}</p>
  <h2>{p.otherModels}</h2>
  <p class="seo-links">{#each p.modelLinks as [href, name] (href)}<a {href}>{name}</a>{/each}</p>
  <p class="t-small"><a href="/{seo.indexPath(p.head.lang)}">{t.back}</a></p>
</Shell>
