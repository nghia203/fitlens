<!-- "Vừa khít": a daily game on the engine's numbers. The rules, the deal and the reference players are in ui/src/game.ts; this page draws
     the graphics card and the hand, and keeps the day's game in localStorage. -->
<script lang="ts">
  import { app } from "#lib/app.svelte.ts";
  import { ctxLabel, fmt, gbNum, num1, path, shortHw, t } from "#lib/core.ts";
  import { finder as F, game as G, seo } from "#lib/vm.ts";
  import Icon from "#lib/Icon.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import ViewHead from "#lib/ViewHead.svelte";

  const KEY = "fitlens:game";
  const d = app.data!;
  const read = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
  function open(mode: G.Mode) {
    const seed = mode === "day" ? G.daySeed(new Date()) : Math.floor(Math.random() * 1e6);
    const rounds = G.deal(d, seed);
    return { rounds, g: (mode === "day" && G.restore(rounds, read(), seed)) || G.newGame(rounds, mode, seed) };
  }
  let s = $state.raw(open("day"));
  const set = (g: G.Game) => { s = { ...s, g }; };
  $effect(() => { if (s.g.mode === "day") try { localStorage.setItem(KEY, JSON.stringify(s.g)); } catch { /* no storage: the game lasts as long as the page */ } });

  const g = $derived(s.g), rounds = $derived(s.rounds);
  const done = $derived(G.finished(rounds, g));
  const r = $derived(rounds[Math.min(g.round, rounds.length - 1)]);
  const over = $derived(G.roundOver(g));
  const used = $derived(G.used(r, g));
  const oom = $derived(used > r.capacity);
  const pct = $derived(G.percent(r, g));
  const scale = $derived(Math.max(used, r.capacity));
  const last = $derived(g.loaded.length ? r.cards[g.loaded.at(-1)!] : null);
  const cap = (x: G.Round) => +gbNum(x.capacity, app.unit).toFixed(1); // 12, or 11.2 in GiB
  const w = (x: number) => `${(100 * x) / scale}%`;
  const refs = $derived(done ? G.reference(rounds, g.seed) : []);
  const bars = $derived([...refs.map((p) => ({ name: G.playerName(p.id), score: p.score, me: false })), { name: t("Bạn", "You"), score: G.total(g), me: true }].sort((a, b) => a.score - b.score));
  const unverified = [...G.CARDS.flatMap((id) => F.sharedUnverified(d, id, [])), ...F.sharedUnverified(d, "", G.QUANTS)];
  const kvLabel = (c: G.Card) => (c.state ? t("KV cache và trạng thái", "KV cache and state") : "KV cache");

  async function share() {
    try { await navigator.clipboard.writeText(G.shareText(rounds, g, seo.SITE + path("game.html"))); app.toast(t("Đã sao chép kết quả", "Result copied")); }
    catch { app.toast(t("Không sao chép được", "Could not copy")); }
  }
</script>

<div class="game-head"><ViewHead page="game.html" /></div>
<div class="game">
  <div class="game-top">
    <Segmented sans items={[{ id: "day", label: t("Hôm nay", "Today") }, { id: "free", label: t("Luyện tập", "Practice") }]} value={g.mode} label={t("Chế độ chơi", "Game mode")} onpick={(m) => { if (m !== g.mode) s = open(m as G.Mode); }} />
    <ol class="game-pips" aria-label={t("Điểm từng card", "Score per card")}>
      {#each rounds as x, i (x.hw.id)}
        {@const p = g.scores[i]}
        <li class={p == null ? (i === g.round ? "now" : "") : G.grade(p)}><span>{cap(x)} {app.unit}</span><b>{p == null ? "–" : p === 0 ? t("Tràn", "Over") : p}</b></li>
      {/each}
    </ol>
  </div>

  {#if !done}
    <div class="gpu" class:oom style="--spin:{(6 - 5.5 * Math.min(1, used / r.capacity)).toFixed(1)}s">
      <span class="gpu-bracket" aria-hidden="true"></span><span class="gpu-pcie" aria-hidden="true"></span>
      <div class="gpu-shroud">
        <div class="gpu-fan" aria-hidden="true"><i></i></div>
        <div class="gpu-mid">
          <div class="gpu-plate"><b>{shortHw(r.hw)}</b><span class={oom ? "c-nofit" : pct >= G.SNUG ? "c-fits" : ""}>{num1(used, app.unit)} / {cap(r)} {app.unit}</span></div>
          <div class="gpu-tank" role="img" aria-label={t(`Đã dùng ${fmt(used, app.unit)} trên ${cap(r)} ${app.unit}`, `${fmt(used, app.unit)} of ${cap(r)} ${app.unit} used`)}>
            <div class="gpu-track">
              {#each g.loaded as i (i)}<span title={G.cardName(r.cards[i])}><i style="width:{w(r.cards[i].weights)}"></i><i class="kv" style="width:{w(r.cards[i].kv)}"></i></span>{/each}
              <em class:cap={oom} style="left:{w(oom ? r.capacity : (r.capacity * G.SNUG) / 100)}"></em>
            </div>
          </div>
          <div class="gpu-legend">
            <span><i class="sw sw-weights" aria-hidden="true"></i>{t("Trọng số", "Weights")}</span><span><i class="sw sw-kv" aria-hidden="true"></i>KV cache</span>
            <span>{oom ? t(`vạch trắng: ${cap(r)} ${app.unit}`, `white line: ${cap(r)} ${app.unit}`) : t(`vạch xanh: ${G.SNUG}%`, `green line: ${G.SNUG}%`)}</span>
          </div>
        </div>
        <div class="gpu-fan" aria-hidden="true"><i></i></div>
      </div>
    </div>

    <p class="game-say" aria-live="polite">
      {#if !last}{t("Nạp cho đầy, đừng để tràn. Chọn lá đầu tiên: trọng số và KV cache của nó chiếm bao nhiêu?", "Fill it up, don't overflow. Pick your first card: how much do its weights and KV cache take?")}
      {:else}
        {#if oom}<b class="c-nofit">{t("Tràn", "Over by")} {fmt(used - r.capacity, app.unit)}.</b>{:else if over}<b class={pct >= G.SNUG ? "c-fits" : ""}>{pct >= G.SNUG ? t(`${pct}%, vừa khít!`, `${pct}%, a snug fit!`) : t(`Chốt ở ${pct}%.`, `Stopped at ${pct}%.`)}</b> {t("Còn trống", "Free:")} {fmt(r.capacity - used, app.unit)}.{/if}
        <b>{last.name} {last.size}</b> {t("chiếm", "takes")} <b>{fmt(last.bytes, app.unit)}</b>: {fmt(last.weights, app.unit)} {t("trọng số", "weights")}, {fmt(last.kv, app.unit)} {kvLabel(last)}.
        {#if last.kv > last.weights}{t(`Ở context ${ctxLabel(last.ctx)}, phần này nặng hơn cả model.`, `At a ${ctxLabel(last.ctx)} context that outweighs the model itself.`)}{/if}
        {#if over}<a href="{path('fit.html')}?{G.fitQuery(r, last)}">{t("Xem cách tính", "See the arithmetic")}</a>{/if}
      {/if}
    </p>

    <!-- One button per slot, kept in place when its card changes, so a keyboard player keeps the focus. -->
    <div class="game-hand" role="group" aria-label={t("Bài trên tay", "Your hand")}>
      {#each g.hand as i, k (k)}
        {@const c = r.cards[i]}
        <button type="button" class="game-card" aria-disabled={over} onclick={() => set(G.load(rounds, g, k))}>
          <span class="n">{c.name}</span><strong>{c.size}</strong>
          <span class="kv"><span class="q">Quant</span><b>{c.quant}</b></span><span class="kv"><span>Context</span><b>{ctxLabel(c.ctx)}</b></span>
          <span class="gb" class:on={g.peek || over}>{g.peek || over ? fmt(c.bytes, app.unit) : `? ${app.unit}`}</span>
        </button>
      {/each}
    </div>

    <div class="game-acts">
      {#if over}<button type="button" class="btn primary l" onclick={() => set(G.nextRound(rounds, g))}>{g.round === rounds.length - 1 ? t("Xem kết quả", "See the result") : t("Card tiếp theo", "Next card")}<Icon name="arrow-right" /></button>
      {:else}<button type="button" class="btn primary l" disabled={!g.loaded.length} onclick={() => set(G.stop(rounds, g))}>{t(`Chốt ${pct} điểm`, `Stop at ${pct}`)}</button>{/if}
      <button type="button" class="btn l" disabled={g.peeked || over} onclick={() => set(G.peek(g))}>{g.peeked ? t("Đã soi bài", "Peek used") : t("Soi bài (1 lần)", "Peek (once)")}</button>
    </div>
  {:else}
    <section class="card pad game-end" aria-label={t("Kết quả", "Result")}>
      <div class="game-total"><b>{G.total(g)}</b> / {rounds.length * 100}</div>
      <p class="t-body-l">{G.verdict(G.total(g), refs)}</p>
      <div class="game-bars">
        {#each bars as b (b.name)}<div class:me={b.me}><span>{b.name}</span><span class="bar"><i style="width:{b.score / rounds.length}%"></i></span><b>{b.score}</b></div>{/each}
      </div>
      <p class="t-small c-tertiary">{t(`Bốn mốc kia là máy chơi trên đúng bộ bài này, điểm trung bình ${G.RUNS} ván.`, `The other four are the computer on this same deal, averaged over ${G.RUNS} games.`)}{g.mode === "day" ? t(" Mai có bộ bài mới.", " A new deal comes tomorrow.") : ""}</p>
      <div class="game-acts">
        <button type="button" class="btn primary l" onclick={share}><Icon name="copy" />{t("Sao chép kết quả", "Copy the result")}</button>
        <button type="button" class="btn l" onclick={() => (s = open("free"))}>{g.mode === "day" ? t("Chơi ván luyện tập", "Play a practice game") : t("Ván khác", "Another game")}</button>
      </div>
    </section>
  {/if}

  <div class="grid-2 game-help">
    <div><h2 class="t-h4">{t("Luật chơi", "Rules")}</h2>
      <p>{t("Năm card, từ 12 đến 48 GB. Mỗi lượt nạp một trong ba lá trên tay; dung lượng thật chỉ hiện sau khi nạp. Chốt lúc nào cũng được: đầy bao nhiêu phần trăm thì được bấy nhiêu điểm. Vượt dung lượng thì card đó 0 điểm. Trong ngày, ai cũng chơi cùng một bộ bài.", "Five cards, from 12 to 48 GB. Each turn, load one of the three in your hand; its real size only shows once loaded. Stop whenever you like: the percentage filled is your score. Go past the memory and that card scores 0. Everyone gets the same deal each day.")}</p></div>
    <div><h2 class="t-h4">{t("Số ở đâu ra", "Where the numbers come from")}</h2>
      <p>{t("Cùng engine với trang Kiểm tra cấu hình: llama.cpp, KV kiểu f16, một phiên, lấy số giữa của khoảng ước lượng. Chưa gồm bộ đệm tính toán của runtime, nên máy thật cần chừa thêm một ít.", "The same engine as the Check a setup page: llama.cpp, f16 KV, one sequence, the middle of the estimate's range. The runtime's compute buffers are not included, so leave a little more room on a real machine.")}
        {#if unverified.length}{t("Dữ liệu chưa xác minh:", "Unverified data:")} {unverified.join(", ")}.{/if}</p></div>
  </div>
</div>
