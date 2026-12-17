// One worker per file for the whole session (views come and go); each request gets its own id and the page's language. Port of the old kit.ts makeAsk.
import { lang } from "./core.ts";
function make(spawn: () => Worker) {
  let worker: Worker | null = null, reqId = 0;
  return function ask<T>(msg: object = {}): Promise<T> {
    worker ??= spawn();
    const w = worker, id = ++reqId;
    return new Promise((resolve, reject) => {
      const on = (e: MessageEvent) => {
        if (e.data.id !== id) return;
        w.removeEventListener("message", on);
        e.data.error ? reject(new Error(e.data.error)) : resolve(e.data);
      };
      w.addEventListener("message", on);
      w.postMessage({ id, lang: lang(), ...msg });
    });
  };
}
export const ask = make(() => new Worker(new URL("../../../ui/src/worker.ts", import.meta.url), { type: "module" }));
export const askMatrix = make(() => new Worker(new URL("../../../ui/src/matrix-worker.ts", import.meta.url), { type: "module" }));

// Latest answer wins: a view that asks again before the worker answered drops the older answer.
export function latest() {
  let n = 0;
  return <T>(p: Promise<T>, ok: (v: T) => void, fail: (e: Error) => void) => {
    const mine = ++n;
    p.then((v) => { if (mine === n) ok(v); }, (e: Error) => { if (mine === n) fail(e); });
  };
}

// The reverse search: the worker keeps data.json after the first request, so later ones carry only the config.
let finderSent: object | null = null;
export function askFinder<T>(data: object, cfg: object): Promise<T> {
  const first = finderSent !== data;
  finderSent = data;
  return ask<T>({ finder: first ? { data, cfg } : { cfg } });
}
