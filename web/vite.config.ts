import adapter from "@sveltejs/adapter-static";
import { sveltekit } from "@sveltejs/kit/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [sveltekit({
    adapter: adapter(),
  })],
  // The engine and the view-models stay in ../engine and ../ui/src and are imported from there.
  server: { fs: { allow: [".."] } },
  worker: { format: "es" },
});
