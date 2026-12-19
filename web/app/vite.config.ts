import react from "@vitejs/plugin-react";
import {defineConfig, loadEnv} from "vite";

// Local dev serves on localhost (which Identity Platform authorizes) and proxies /v1 and
// /privacy to the backend, mirroring firebase.json's same-origin rewrites in production.
export default defineConfig(({mode}) => {
  const env = loadEnv(mode, process.cwd(), "");
  const apiTarget = env.VITE_API_TARGET || "http://127.0.0.1:8000";
  const proxy = {target: apiTarget, changeOrigin: true};
  return {
    plugins: [react()],
    server: {
      host: "localhost",
      port: 3050,
      strictPort: true,
      proxy: {
        "/v1": proxy,
        "/privacy": proxy,
      },
    },
  };
});
