// Svelte action: a number that changes counts to its new value (150 ms, off with reduced motion).
export function tw(node: HTMLElement, text: string) {
  tween(node, text);
  return { update: (t: string) => tween(node, t) };
}

const reduce = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
// Sets text; when the old and new text are the same number with the same suffix, counts quickly from one to the other.
export function tween(e: HTMLElement, text: string) {
  const re = /^(-?[\d,]*\.?\d+)(.*)$/;
  const a = re.exec(e.textContent ?? ""), b = re.exec(text);
  e.textContent = text;
  if (!a || !b || a[2] !== b[2] || reduce()) return;
  const from = Number(a[1].replace(/,/g, "")), to = Number(b[1].replace(/,/g, "")), dec = (b[1].split(".")[1] ?? "").length;
  if (from === to || !isFinite(from) || !isFinite(to)) return;
  const t0 = performance.now();
  const step = (t: number) => {
    const k = Math.min(1, (t - t0) / 150);
    if (e.textContent !== text && k > 0 && (e as unknown as { _tw?: number })._tw !== t0) return;
    (e as unknown as { _tw?: number })._tw = t0;
    e.textContent = k < 1 ? (from + (to - from) * k).toFixed(dec) + b[2] : text;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
