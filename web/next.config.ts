import path from "node:path";
import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // El boton flotante "N" de desarrollo tapaba texto en la demo local.
  devIndicators: false,
  turbopack: {
    // Keeps this app's own folder as the workspace root.
    root: path.join(__dirname),
  },
};

export default nextConfig;
