// Engine runs here, off the main thread. The UI only posts inputs and receives results.
import { fitMemory, type FitInput } from "../../engine/src/fit.ts";
import { KV_BYTES } from "../../engine/src/memory.ts";

self.onmessage = (e: MessageEvent<{ id: number; input?: FitInput }>) => {
  const { id, input } = e.data;
  try {
    // No input = handshake: tell the UI which KV dtypes the engine knows.
    self.postMessage(input ? { id, result: fitMemory(input) } : { id, kvDtypes: Object.keys(KV_BYTES) });
  } catch (err) {
    self.postMessage({ id, error: (err as Error).message });
  }
};
