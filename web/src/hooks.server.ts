import type { Handle } from "@sveltejs/kit/hooks";
// Runs when the pages are prerendered: the app views get body class "app", the home and search pages "lp"; pages under /en/ are lang="en".
export const handle: Handle = ({ event, resolve }) => resolve(event, {
  transformPageChunk: ({ html }) => html.replace("%lang%", event.url.pathname.startsWith("/en/") ? "en" : "vi")
    .replace("%body%", event.route.id?.startsWith("/(app)") ? "app" : "lp"),
});
