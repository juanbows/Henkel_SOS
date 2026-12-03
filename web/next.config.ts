import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // El boton flotante "N" de desarrollo tapaba texto en la demo local.
  devIndicators: false,
  turbopack: {
    // Keeps this app's own package-lock.json as the workspace root instead of
    // the repo-root one (which only pins the Supabase CLI, unrelated to this app).
    root: path.join(__dirname),
  },
};

export default nextConfig;
