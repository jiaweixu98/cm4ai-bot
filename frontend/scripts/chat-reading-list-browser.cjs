// Local development providers and disposable database. Only the model response is simulated.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const { chromium } = require("playwright");
const graph = process.env.GRAPH_SMOKE_BASE || "http://127.0.0.1:4173";
const chat = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
for (const address of [graph, chat]) assert.ok(["127.0.0.1","localhost"].includes(new URL(address).hostname));

(async () => {
  const browser = await chromium.launch({headless:true, channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    for (const [provider, width] of [["google",320],["orcid",1280]]) {
      const context = await browser.newContext({viewport:{width,height:850}});
      const signIn = await context.request.get(graph + "/auth/" + provider, {maxRedirects:0});
      assert.equal(signIn.status(), 303);
      const auth = await context.request.get(graph + "/api/matrix/session-auth");
      assert.equal(auth.status(), 200);
      const headers = {"x-matrix-user-token":(await auth.json()).token};
      // Standalone local Next is mounted at /; supply the graph-issued identity as the
      // embedded graph handoff normally does before opening that origin.
      const mapping = provider === "orcid" ? await (await context.request.get(graph + "/api/node-mapping")).json() : {};
      if (provider === "orcid") assert.ok(mapping.authorId);
      const aid = mapping.authorId || "unlinked";
      await context.addInitScript(token => sessionStorage.setItem("matrix_user_token", token), headers["x-matrix-user-token"]);
      const page = await context.newPage();
      const errors = [];
      page.on("pageerror", error => errors.push(error.message));
      let replies = 0;
      await page.route("**/api/chat-lite", async route => {
        replies++;
        const citations = [{title:"Cross-cohort voice benchmarks",year:2024,source:"local_catalog",url:"https://doi.org/10.5555/voice",evidence_id:"paper:"+replies}];
        if (replies === 2) citations.push({title:"Portable clinical metadata",source:"catalog_library",year:2025,evidence_id:"work:second"});
        await route.fulfill({json:{action:"agent",reply:"Evidence for this question [1].",result_update:"keep",citations}});
      });
      await page.goto(chat + "/?fresh=1&aid=" + aid);
      const composer = page.getByRole("textbox",{name:"Describe the research help you need"});
      const opener = page.getByRole("button",{name:/Cited papers/});
      const subject = `Reading list check ${provider} ${Date.now()}`;
      await composer.waitFor();
      assert.equal(await opener.count(), 0);
      for (const [index,question] of [subject,"Find another paper on clinical metadata."].entries()) {
        await composer.fill(question);
        await page.getByRole("button",{name:"Send message",exact:true}).click();
        await page.getByRole("button",{name:`Cited papers (${index+1})`}).waitFor();
      }
      await opener.click();
      const dialog = page.getByRole("dialog",{name:"Papers cited in this chat"});
      await dialog.getByText("2024 · Cited in 2 replies").waitFor();
      assert.equal(await dialog.getByRole("listitem").count(),2);
      assert.equal(await dialog.getByRole("link").getAttribute("href"),"https://doi.org/10.5555/voice");
      const rect = await dialog.boundingBox();
      assert.ok(rect.x >= 0 && rect.x + rect.width <= width + 1);
      const downloadWait = page.waitForEvent("download");
      await dialog.getByRole("button",{name:/Download references/}).click();
      const download = await downloadWait;
      const ris = await fs.readFile(await download.path(),"utf8");
      assert.equal(download.suggestedFilename(),"ask-talentkg-reading-list.ris");
      assert.equal(ris.match(/^TY  - /gm).length,2);
      assert.ok(ris.includes("DO  - 10.5555/voice") && !ris.includes(subject));
      await page.keyboard.press("Escape");
      assert.ok(await opener.evaluate(node => node === document.activeElement));
      // Verify durable server state before checking history restoration.
      let saved;
      for (let attempt=0;attempt<30 && !saved;attempt++) {
        const response = await context.request.get(chat+"/api/chat-sessions",{headers});
        assert.equal(response.status(),200);
        for (const session of (await response.json()).sessions) {
          if (session.title !== subject) continue;
          const detail = await context.request.get(chat+"/api/chat-sessions/"+session.id,{headers});
          const record = (await detail.json()).session;
          if (record.messages.filter(m=>m.role==="assistant" && m.citations?.length).length===2) saved=record;
        }
        if (!saved) await page.waitForTimeout(150);
      }
      assert.ok(saved,"Both cited replies must be saved in the local database");
      await page.goto(chat + "/?fresh=1&aid=" + aid);
      await page.getByText("What should we work on?",{exact:true}).waitFor();
      assert.equal(await opener.count(),0);
      await page.goto(chat + "/?aid=" + aid + "&session=" + saved.id);
      await opener.click();
      await dialog.getByText("2024 · Cited in 2 replies").waitFor();
      assert.equal(replies,2);
      assert.deepEqual(errors,[]);
      console.log(provider,width,"live conversation, download, Escape, new chat and restored history passed.");
      await context.close();
    }
  } finally { await browser.close(); }
})().catch(err=>{ console.error(err);process.exitCode=1; });
