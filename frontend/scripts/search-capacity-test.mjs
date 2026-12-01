import assert from "node:assert/strict";
import {POST} from "../app/api/search-people/route.js";
import {searchCandidates} from "../app/lib/api.js";

const calls = [];
const originalFetch = globalThis.fetch;
try {
  for (const mentor of [true, false]) {
    const controller = new AbortController();
    const req = new Request("http://local/api/search-people", {method:"POST",signal:controller.signal,
      headers:{"content-type":"application/json","x-matrix-user-token":"fixture"},
      body:JSON.stringify({query:"research",bridge2ai_only:mentor,team_member_ids:[13],research_plan:{schema_version:"research-fit-v1"}})});
    globalThis.fetch = async (url, options) => {
      calls.push([url,options]);
      return Response.json({detail:"busy"},{status:429,headers:{"Retry-After":"2"}});
    };
    const response = await POST(req);
    const [url, options] = calls.at(-1);
    assert.equal(new URL(url).pathname, mentor ? "/api/search" : "/api/search-outside-network");
    assert.equal(options.signal, req.signal);
    assert.equal(options.headers["x-matrix-user-token"],"fixture");
    assert.deepEqual(JSON.parse(options.body),{aid:"unlinked",query:"research",top_k:8,
      team_member_ids:["13"],research_plan:{schema_version:"research-fit-v1"},
      ...(mentor ? {bridge2ai_only:true,outside_network:false} : {})});
    assert.equal(response.status,429);
    assert.equal(response.headers.get("Retry-After"),"2");
    assert.match((await response.json()).error,/retry/i);
    globalThis.fetch = async () => Response.json({error:"busy"},{status:429});
    await assert.rejects(searchCandidates({query:"research"}), /retry/i);
  }
  const controller = new AbortController();
  const req = new Request("http://local/api/search-people",{method:"POST",signal:controller.signal,body:'{"query":"left"}'});
  globalThis.fetch = async (_url,options) => {
    controller.abort();
    options.signal.throwIfAborted();
  };
  assert.equal((await POST(req)).status,499);
} finally { globalThis.fetch = originalFetch; }
