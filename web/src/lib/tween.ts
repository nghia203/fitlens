import { tween } from "./core.ts";
// Svelte action over the current site's tween: a number that changes counts to its new value (150 ms, off with reduced motion).
export function tw(node: HTMLElement, text: string) {
  tween(node, text);
  return { update: (t: string) => tween(node, t) };
}
