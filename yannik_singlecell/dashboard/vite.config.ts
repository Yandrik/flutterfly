import { defineConfig } from "vite";

const SIM_SERVER = "http://127.0.0.1:8080";

export default defineConfig(({ mode }) => ({
  // Relative asset URLs, so sim-server can serve dist/ from any mount point, and the local build
  // works from any folder of a static host.
  base: "./",
  server: {
    host: true,
    proxy: {
      "/api": { target: SIM_SERVER, changeOrigin: true },
      "/ws": { target: SIM_SERVER, changeOrigin: true, ws: true },
    },
  },
  build:
    mode === "browser"
      ? // The simulation in the browser: static files, no sim-server (`pnpm build:browser`).
        { target: "es2022", outDir: "dist-browser", emptyOutDir: true, rollupOptions: { input: "local.html" } }
      : { target: "es2022", outDir: "dist", emptyOutDir: true },
}));
