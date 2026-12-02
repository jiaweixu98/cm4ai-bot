const assert = require("node:assert/strict");
const { chromium } = require("playwright");

(async () => {
  const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    const ctx = await browser.newContext();
    await ctx.addInitScript(() => {
      sessionStorage.setItem("matrix_user_token","qa-test-token");
      window.cancelledLookups = [];
      const read = window.fetch;
      window.fetch = function(url, options) {
        if (/\/api\/author\/\d+$/.test(url))
          options?.signal?.addEventListener("abort", () => window.cancelledLookups.push(String(url)), {once:true});
        return read.apply(this, arguments);
      };
    });
    const hold = Promise.withResolvers();
    let requested = "", focalId = "101";
    await ctx.route("**/review-map-label",route => route.fulfill({contentType:"text/html",body:
      '<iframe style="width:100%;height:80vh" src="/?fresh=1&embedded=1&aid=unlinked"></iframe><script>window.opened=[];addEventListener("message",e=>{if(e.data.type==="bridge2ai-explore")opened.push(e.data.filters.author_id)})</script>'}));
    await ctx.route("**/api/**", async route => {
      const req = route.request(), path = new URL(req.url()).pathname;
      let json={}, status=200;
      if (path === "/api/chat-lite") json = {action:"agent",reply:"A coauthor search for "+focalId,
        result_update:"clear", explore_filters:{author_id:focalId,coauthors_only:true,from_year:2018,to_year:2025}};
      if (path === "/api/chat-sessions" && req.method() === "GET") json = {sessions:[]};
      else if (path.startsWith("/api/chat-sessions")) json = {session:{...req.postDataJSON(),id:"session",revision:1}};
      if (/^\/api\/author\/\d+$/.test(path)) {
        const id=path.split("/").pop();
        requested=id;
        if (id === "102") await hold.promise;
        if (id === "104") status=503;
        json={id,name:{"101":"Zac Wennber-Smith","102":"Stale researcher","103":"New researcher"}[id]};
      }
      await route.fulfill({json,status}).catch(()=>{});
    });
    const page=await ctx.newPage();
    await page.goto(base+"/review-map-label");
    const frame=page.frameLocator("iframe");
    const composer=frame.getByRole("textbox",{name:"Describe the research help you need"});
    const handoff=frame.getByRole("button",{name:/Show coauthors on map/});
    async function search(id) {
      focalId=id; await composer.fill("Find coauthors for "+id);
      await composer.press("Enter");
      await frame.getByText("A coauthor search for "+id,{exact:true}).waitFor();
    }
    await search("101");
    await handoff.getByText("Zac Wennber-Smith · 2018–2025",{exact:true}).waitFor();
    await search("102");
    await handoff.getByText("2018–2025",{exact:true}).waitFor();
    assert.equal(requested,"102");
    assert.ok(await handoff.isEnabled());
    await search("103");
    await handoff.getByText("New researcher · 2018–2025",{exact:true}).waitFor();
    assert.ok(await composer.evaluate(()=>window.cancelledLookups.some(url=>url.endsWith("/102"))));
    hold.resolve();
    await search("104");
    await handoff.getByText("2018–2025",{exact:true}).waitFor();
    await handoff.click();
    await page.waitForFunction(()=>opened.includes("104"));
    console.log("PASS missing local focal name, stale lookup cancelled, failed summary leaves map action usable");
  } finally { await browser.close(); }
})().catch(error=>{ console.error(error); process.exitCode=1; });
