import assert from "node:assert/strict";
import nextConfig from "../next.config.mjs";
import { chatBackendUrl } from "../server/upstreams.mjs";

async function expectUpstream(url) {
  assert.equal(chatBackendUrl(), url);
  const { fallback } = await nextConfig.rewrites();
  assert.equal(fallback.find(rule => rule.source === "/api/:path*").destination, url + "/api/:path*");
}

delete process.env.MATRIX_BACKEND_URL;
delete process.env.MATRIX_BACKEND_PORT;
await expectUpstream("http://127.0.0.1:8100");
process.env.MATRIX_BACKEND_PORT = "8000";
await expectUpstream("http://127.0.0.1:8000");
process.env.MATRIX_BACKEND_PORT = "18781";
await expectUpstream("http://127.0.0.1:18781");
process.env.MATRIX_BACKEND_URL = "http://example.test:9876/";
await expectUpstream("http://example.test:9876");

const { graphBackendUrl } = await import("../server/upstreams.mjs");
const { mkdtempSync, mkdirSync, writeFileSync, rmSync } = await import("node:fs");
const { tmpdir } = await import("node:os");
const { join } = await import("node:path");
const { spawnSync } = await import("node:child_process");
const { fileURLToPath } = await import("node:url");
const check = fileURLToPath(new URL("./check-built-upstreams.mjs", import.meta.url));
const directory = mkdtempSync(join(tmpdir(), "chat-built-upstreams-"));
try {
  delete process.env.GRAPH_BACKEND_URL;
  process.env.NODE_ENV = "production";
  assert.equal(graphBackendUrl(), "http://127.0.0.1:5173");
  process.env.NODE_ENV = "development";
  assert.equal(graphBackendUrl(), "http://127.0.0.1:4173");
  process.env.NODE_ENV = "production";
  const rewrites = await nextConfig.rewrites();
  assert.ok(rewrites.fallback.some(rule => rule.destination === graphBackendUrl() + "/api/account"));
  mkdirSync(join(directory, ".next"));
  writeFileSync(join(directory, ".next", "routes-manifest.json"), JSON.stringify({ rewrites }));
  const run = env => spawnSync(process.execPath, [check], { cwd:directory, env:{...process.env, ...env}, encoding:"utf8" });
  assert.equal(run({}).status, 0);
  assert.equal(run({MATRIX_BACKEND_URL:"http://changed.test"}).status, 1);
  writeFileSync(join(directory, ".env.production.local"), "GRAPH_BACKEND_URL=http://changed.test\n");
  assert.equal(run({}).status, 1, "Next's env files must participate in the startup check");
} finally {
  rmSync(directory, {recursive:true, force:true});
}
