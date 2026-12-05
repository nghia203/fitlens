// Separate worker for view 3 so the shared worker.ts stays untouched. Same engine, one fitMemory per grid cell.
import { fitMemory, type FitInput } from "../../engine/src/fit.ts";
import { KV_BYTES } from "../../engine/src/memory.ts";

self.onmessage = (e: MessageEvent<{ id: number; inputs?: FitInput[] }>) => {
  const { id, inputs } = e.data;
  try {
    // No inputs = handshake: the KV dtypes the engine knows.
    self.postMessage(inputs ? { id, results: inputs.map(fitMemory) } : { id, kvDtypes: Object.keys(KV_BYTES) });
  } catch (err) {
    self.postMessage({ id, error: (err as Error).message });
  }
};
