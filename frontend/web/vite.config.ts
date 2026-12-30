import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // FastAPI reserves /assets for existing media and mounts the SPA at /app-assets.
  build: { assetsDir: "assets" },
  experimental: {
    renderBuiltUrl(filename) {
      if (filename.startsWith("assets/")) return "/app-assets/" + filename.slice(7);
    },
  },
  test: {
    environment: "jsdom",
    clearMocks: true,
    restoreMocks: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
      "/assets": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
