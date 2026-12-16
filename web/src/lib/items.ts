// Model and hardware options for the pickers, with the design's meta lines and an optional verdict per option.
import { byGeneration, familyOf, hwGroup, hwMeta, modelLogo, modelMeta, modelName, shortHw, t, UNVERIFIED, type ModelRec, type UiData, type Verdict } from "./core.ts";

export function modelItems(models: ModelRec[], verdict?: (id: string) => Verdict | null) {
  return models.map((m) => ({ id: m.id, main: modelName(m.id), group: familyOf(m.id), logo: modelLogo(m.id), keywords: m.id,
    meta: modelMeta(m) + (m.status === "provisional" ? ` · ${UNVERIFIED()}` : "") + (m.warning ? t(" · ⚠ có cảnh báo", " · ⚠ has a warning") : ""), verdict: verdict && (() => verdict(m.id)) }));
}
export function hwItems(d: UiData, verdict?: (id: string) => Verdict | null) {
  return [...d.hardware].sort(byGeneration).map((h) => ({ id: h.id, main: shortHw(h), meta: hwMeta(h) + (h.status === "provisional" ? ` · ${UNVERIFIED()}` : ""),
    group: hwGroup(h.id), ic: "microchip", keywords: `${h.name} ${h.vendor ?? ""}`, verdict: verdict && (() => verdict(h.id)) }));
}
