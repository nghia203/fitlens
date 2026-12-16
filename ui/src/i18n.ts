// The language of the page being drawn: Vietnamese at /, English under /en/. web/src/routes/+layout.svelte sets it from the URL before
// any component draws (switching language loads the page again); the worker gets it with each request. Text is always built at call
// time with t(vi, en), never in a module-level constant, so one server render cannot leak its language into the next.
export type Lang = "vi" | "en";
let cur: Lang = "vi";
export const setLang = (l: Lang) => { cur = l; };
export const lang = () => cur;
export const t = (vi: string, en: string) => (cur === "en" ? en : vi);
// The address of a page of the app in the current language: "fit.html" → /fit.html or /en/fit.html, "index.html" → / or /en/.
export const path = (page: string, l: Lang = cur) => (l === "en" ? "/en/" : "/") + (page === "index.html" ? "" : page);
// The page a pathname shows, whatever its language: /en/fit.html → "fit.html", / → "index.html".
export const pageOf = (pathname: string) => pathname.replace(/^\/(en\/)?/, "") || "index.html";
