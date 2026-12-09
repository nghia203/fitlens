// The only place colours are defined. Okabe-Ito blue/orange: distinguishable with common colour-vision deficiencies
// and by lightness in greyscale; Okabe-Ito bluish green for the recurrent state sits between them in lightness. Segments also carry text labels, so colour is never the only cue.
export type Part = "weights" | "kv" | "recurrent" | "overhead" | "free";

const light = {
  bg: "#ffffff",
  fg: "#1a1a1a",
  muted: "#5c5c5c",
  panel: "#f2f4f7", // control panel and formula blocks (site chrome, not data)
  rule: "#d8dde3",
  weights: "#0072B2",
  kv: "#E69F00",
  onWeights: "#ffffff",
  onKv: "#000000",
  recurrent: "#009E73",
  onRecurrent: "#000000",
  sliding: "#CC79A7", // sliding-window layer marker (view 4)
  // View 6, one shade per user cycling: all KV (orange family), neighbours differ in lightness, not only hue.
  user0: "#E69F00",
  user1: "#8F6200",
  user2: "#F6CD73",
  overhead: "#9e9e9e",
  free: "transparent",
  freeStroke: "#5c5c5c",
  band: "#1a1a1a",
  capacity: "#1a1a1a",
  fits: "#007a4d",
  tight: "#8a5a00",
  no_fit: "#b00020",
};

const dark: typeof light = {
  bg: "#121212",
  fg: "#eeeeee",
  muted: "#b0b0b0",
  panel: "#1c2127",
  rule: "#323a43",
  weights: "#56B4E9",
  kv: "#E69F00",
  onWeights: "#000000",
  onKv: "#000000",
  recurrent: "#009E73",
  onRecurrent: "#000000",
  sliding: "#CC79A7",
  user0: "#E69F00",
  user1: "#9C6B00",
  user2: "#F6CD73",
  overhead: "#8a8a8a",
  free: "transparent",
  freeStroke: "#b0b0b0",
  band: "#eeeeee",
  capacity: "#eeeeee",
  fits: "#4cc38a",
  tight: "#f0b429",
  no_fit: "#ff6b81",
};

export const themes = { light, dark };
export type ThemeName = keyof typeof themes;

export function applyTheme(name: ThemeName, root: HTMLElement): void {
  for (const [k, v] of Object.entries(themes[name])) root.style.setProperty(`--c-${k}`, v);
  root.dataset.theme = name;
}
