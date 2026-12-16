<!-- Verdict badge (fits / tight / no fit), "accent" with a text, or the "unverified data" badge. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { t, vcls, verdictLabel, type Verdict } from "./core.ts";
  let { v, text }: { v: Verdict | string; text?: string } = $props();
  const ICON = { fits: "check", tight: "equal-approximately", nofit: "x" } as const;
</script>
{#if v === "accent"}<span class="badge accent">{text ?? ""}</span>
{:else if v === "unverified"}<span class="badge" title={t("Có đầu vào chưa có số đo thật hoặc chưa qua kiểm chứng", "Some inputs have no real measurement or are not checked yet")}><Icon name="info" size={12} />{t("Dữ liệu chưa xác minh", "Unverified data")}</span>
{:else}<span class="badge {vcls(v)}"><Icon name={ICON[vcls(v)]} size={12} />{text ?? verdictLabel(v)}</span>{/if}
