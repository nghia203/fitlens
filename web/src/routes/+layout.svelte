<!-- Every page of the app (home and the eight views): data.json is loaded once per visit; the config lives in sessionStorage and the
     address bar stays clean: a query that came with a link is read, then dropped (app.svelte.ts). -->
<script lang="ts">
  import { onMount } from "svelte";
  import { afterNavigate, onNavigate, replaceState } from "$app/navigation";
  import { page } from "$app/state";
  import { app } from "#lib/app.svelte.ts";
  import { setLang } from "#lib/core.ts";

  let { children } = $props();
  // Before anything draws: every text is built with t() in this language. A page keeps it; the language switch loads the other page.
  setLang(page.url.pathname.startsWith("/en/") ? "en" : "vi");
  const clean = () => { if (location.search) replaceState(location.pathname + location.hash, page.state); };
  onMount(async () => { await app.load(); clean(); });
  $effect(() => { app.save(); });
  // Leaving a view drops what it left on the shell; a link's query is read before the new page draws.
  onNavigate((nav) => {
    if (nav.from?.route.id !== nav.to?.route.id) app.leaveView();
    app.arrive(nav.to?.url.search ?? "");
  });
  afterNavigate(({ type }) => { if (type !== "enter") clean(); });
  // The server sets body's class for the first page only (hooks.server.ts): "app" for the views, "lp" for the home page. Moving between
  // them in the browser keeps the body, so the class follows the route here, and the app's body flags go with the app.
  $effect.pre(() => {
    const inApp = !!page.route.id?.startsWith("/(app)"), b = document.body.classList;
    b.toggle("app", inApp); b.toggle("lp", !inApp);
    if (!inApp) b.remove("insp-open", "nav-sheet");
  });
</script>
{@render children()}
