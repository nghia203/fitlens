import adapter from "@sveltejs/adapter-static";
import { sveltekit } from "@sveltejs/kit/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [sveltekit({
    adapter: adapter(),
    // TEMP while porting: views not yet ported are 404.
    prerender: { handleHttpError: ({ path, message }) => { console.warn("prerender:", path, message); } },
  })],
  // The engine and the view-models stay in ../engine and ../ui/src and are imported from there.
  server: { fs: { allow: [".."] } },
  worker: { format: "es" },
});
