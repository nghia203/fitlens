import adapter from "@sveltejs/adapter-static";
import { sveltekit } from "@sveltejs/kit/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [sveltekit({
    adapter: adapter(),
    // "/" is the home page, which stays a separate page of the current site.
    prerender: { handleHttpError: ({ path, message }) => { if (path !== "/") throw new Error(message); } },
  })],
  // The engine and the view-models stay in ../engine and ../ui/src and are imported from there.
  server: { fs: { allow: [".."] } },
  worker: { format: "es" },
});
