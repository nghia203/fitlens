// Spike: the logic is not ported, it is imported from the current site (pure modules, unit-tested there).
export { buildView, clampContext, fitInput, fmt, gpuCount, MAX_GPUS, rangeText, UNVERIFIED, type Config, type Detail, type Input, type HardwareRec, type ModelRec, type UiData, type Unit, type View } from "../../../ui/src/fitbar.ts";
export { ctxLabel, DEFAULTS, FEATURED, gbNum, sourceLabel, HW_TABS, hwMeta, modelLogo, modelMeta, modelName, niceScale, num1, pickId, posInt, quickFit, rangeGB, shortHw, stackName, vcls, verdictLabel, type PickItem, type V } from "../../../ui/src/kit.ts";
export { byGeneration, familyOf, hwGroup } from "../../../ui/src/picker.ts";
export { carry, DESC, GROUPS, mergeQuery, PAGES } from "../../../ui/src/nav.ts";
export { ICONS } from "../../../ui/src/icons.ts";
export { maxContextText, type CurveResult } from "../../../ui/src/curve.ts";
export { KV_BYTES, type KvDtype } from "../../../engine/src/memory.ts";
export type { Verdict } from "../../../engine/src/fit.ts";
export { COMPARE, eachHw, gpusOf, isMix, parseAsk } from "../../../ui/src/ask.ts";
export { isLocal, LOCAL_PREFIX, LOCAL_QUANT, localModel, quantsFor, readHeaders, type LocalModel } from "../../../ui/src/gguf.ts";
export const GITHUB = "https://github.com/nghia203/fitlens";
export const METHOD = `${GITHUB}/blob/main/docs/data-policy.md`;
export { lang, localize, pageOf, path, setLang, t, type Lang } from "../../../ui/src/i18n.ts";
