// Next bakes fallback rewrites into the build. Its route handlers read current
// runtime configuration. Refuse to send one conversation to two deployments.
import { readFileSync } from "node:fs";
import nextEnv from "@next/env";
import nextConfig from "../next.config.mjs";

process.env.NODE_ENV ||= "production";
nextEnv.loadEnvConfig(process.cwd(), false);
const manifestPath = ".next/routes-manifest.json";
let built;
try {
  built = JSON.parse(readFileSync(manifestPath, "utf8")).rewrites.fallback;
} catch {
  console.error("The Next production route manifest is unavailable. Build this checkout before starting Chat.");
  process.exit(1);
}
const { fallback } = await nextConfig.rewrites();
const matches = Array.isArray(built) && built.length === fallback.length &&
  fallback.every((rule, index) => rule.source === built[index].source &&
    rule.destination === built[index].destination);
if (!matches) {
  console.error("The compiled Chat or Graph upstream differs from the current configuration. " +
    "Run npm run build in a separate release checkout with the intended MATRIX_BACKEND_URL, " +
    "MATRIX_BACKEND_PORT and GRAPH_BACKEND_URL, then start that checkout.");
  process.exitCode = 1;
}
