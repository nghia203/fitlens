// Engine runs here, off the main thread. The UI only posts inputs and receives results.
import { fitMemory, type FitInput } from "../../engine/src/fit.ts";
import { KV_BYTES } from "../../engine/src/memory.ts";
import { buildCurve } from "./curve.ts";
import { buildFinder, type FinderConfig } from "./finder.ts";
import { buildGrid, type GridInput } from "./gpugrid.ts";
import { buildLayers, type LayersInput } from "./layers.ts";
import { buildRoofline, type RooflineInput } from "./roofline.ts";
import { buildServe, vllmSupport, type ServeInput } from "./serve.ts";
import type { UiData } from "./fitbar.ts";
import { setLang, type Lang } from "./i18n.ts";

type Msg = { id: number; lang?: Lang; input?: FitInput; curve?: { input: FitInput; modelMax: number; n?: number }; layers?: LayersInput; grid?: GridInput; serve?: ServeInput; support?: UiData; roofline?: RooflineInput; finder?: { data?: UiData; cfg: FinderConfig } };
// The reverse search reads every model: data.json comes once (the first finder request) and stays here.
let finderData: UiData | null = null;
self.onmessage = (e: MessageEvent<Msg>) => {
  const { id, input, curve, layers, grid, serve, support, roofline, finder } = e.data;
  setLang(e.data.lang ?? "vi"); // the text the view-models build here is in the page's language
  try {
    // No input = handshake: tell the UI which KV dtypes the engine knows.
    if (finder?.data) finderData = finder.data;
    if (finder && !finderData) throw new Error("finder: no data sent yet");
    self.postMessage(finder ? { id, finder: buildFinder(finderData!, finder.cfg) } : roofline ? { id, roofline: buildRoofline(roofline) } : serve ? { id, serve: buildServe(serve) } : support ? { id, support: vllmSupport(support) } : grid ? { id, grid: buildGrid(grid) } : layers ? { id, layers: buildLayers(layers) } : curve ? { id, curve: buildCurve(curve.input, curve.modelMax, curve.n) }
      : input ? { id, result: fitMemory(input) } : { id, kvDtypes: Object.keys(KV_BYTES) });
  } catch (err) {
    self.postMessage({ id, error: (err as Error).message });
  }
};
