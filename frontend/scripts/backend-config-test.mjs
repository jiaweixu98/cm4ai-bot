import assert from "node:assert/strict";
import nextConfig from "../next.config.mjs";
import { chatBackendUrl } from "../server/chatBackend.mjs";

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
