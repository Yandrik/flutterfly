import { defineConfig } from "vite";

const SIM_SERVER = "http://127.0.0.1:8080";

export default defineConfig({
  // Relative asset URLs, so sim-server can serve dist/ from any mount point.
  base: "./",
  server: {
    host: true,
    proxy: {
      "/api": { target: SIM_SERVER, changeOrigin: true },
      "/ws": { target: SIM_SERVER, changeOrigin: true, ws: true },
    },
  },
  build: { target: "es2022", outDir: "dist", emptyOutDir: true },
});
