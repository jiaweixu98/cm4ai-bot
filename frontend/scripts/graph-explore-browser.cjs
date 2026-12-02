// Run on a local same-origin Graph + /matrix preview, a test account and the test database.
// The search filters come from the actual coauthor tool. Only assistant wording and a
// transient save failure are simulated. The Graph search and all other saves use the services.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const base = process.env.GRAPH_CHAT_BASE || "http://127.0.0.1:4192";
assert.ok(["localhost","127.0.0.1"].includes(new URL(base).hostname));
(async()=>{
  const browser=await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL||"chrome"});
  try {
    for(const [provider,width] of [["orcid",1280],["google",390]]) {
      const context=await browser.newContext({viewport:{width,height:940},reducedMotion:"reduce"});
      const page=await context.newPage(), errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      assert.equal((await context.request.post(base+"/auth/"+provider,{headers:{Origin:base},form:{terms:"2026-12-01"},maxRedirects:0})).status(),303);
      const {token}=await (await context.request.get(base+"/api/matrix/session-auth")).json();
      assert.ok(token);
      const {filters}=await (await context.request.get(base+"/matrix/api/author/5101834496/explore-coauthors?from_year=2018&to_year=2025")).json();
      assert.equal(filters.coauthors_only,true);
      assert.equal(filters.from_year,2018);
      // Replayed explicit zero-paper scope must remain distinct from unrestricted works.
      if(provider==="google") filters.work_ids=[];
      const question="Graph handoff "+provider+" "+Date.now();
      let failSave=false, saveGate=null, sessionId, nextReply, turns=0;
      const sentFilters=[];
      const saves=[];
      await context.route("**/api/chat-sessions/*",async route=>{
        if(failSave && route.request().method()==="PUT") return route.fulfill({status:503,json:{detail:"Temporary fixture failure"}});
        if(saveGate && route.request().method()==="PUT") {
          saveGate.started.resolve();
          await saveGate.release.promise;
        }
        return route.fallback();
      });
      page.on("response",response=>{
        if(response.request().method()==="PUT" && new URL(response.url()).pathname.includes("/chat-sessions/")) saves.push(response.status());
      });
      await context.route("**/api/chat-lite",route=>{
        const body=route.request().postDataJSON();
        sessionId=body.chat_session_id;
        sentFilters.push(body.explore_filters);
        return route.fulfill({json:{action:"agent",reply:"Search response "+(++turns),...nextReply}});
      });
      const onboarding=page.getByRole("dialog",{name:"My graph profile"});
      await page.addLocatorHandler(onboarding,()=>onboarding.getByRole("button",{name:"Close",exact:true}).click());
      await page.goto(base);
      await page.getByLabel("Search the knowledge graph").waitFor({timeout:90000});
      const openChat=()=>page.getByRole("navigation",{name:"Research workspace"}).getByRole("button",{name:"Ask TalentKG",exact:true}).click();
      await openChat();
      const frame=page.frameLocator("iframe[title='Ask TalentKG']");
      const input=frame.getByLabel("Describe the research help you need");
      const explore=frame.getByRole("button",{name:/Show coauthors on map/});
      const send=async(text,reply)=>{
        const sequence=turns+1;
        nextReply=reply;
        await input.fill(text);
        await frame.getByRole("button",{name:"Send message",exact:true}).click();
        await frame.getByText("Search response "+sequence,{exact:true}).last().waitFor();
      };
      await input.waitFor();
      assert.equal(await explore.count(),0);
      await send(question,{result_update:"clear",explore_filters:filters});
      await explore.waitFor({timeout:6000});
      await input.fill("Keep this unsent draft");
      await explore.click();
      assert.equal(await input.inputValue(),"Keep this unsent draft");
      failSave=true;
      await send("Keep the current coauthor search",{result_update:"keep"});
      await explore.click();
      await frame.getByText("Could not save this conversation. Please retry before opening the graph.").waitFor();
      assert.ok(saves.includes(503));
      assert.equal(await page.getByRole("region",{name:"Map filters"}).count(),0);
      failSave=false;
      saveGate={started:Promise.withResolvers(),release:Promise.withResolvers()};
      await explore.click();
      await saveGate.started.promise;
      await input.fill("Draft typed while the save is pending");
      saveGate.release.resolve();
      saveGate=null;
      await explore.waitFor();
      assert.equal(await input.inputValue(),"Draft typed while the save is pending");
      await input.fill("");
      const graphSearch=page.waitForResponse(r=>new URL(r.url()).pathname==="/api/explore" && r.request().method()==="POST");
      await explore.click();
      const result=await graphSearch;
      assert.equal(result.status(),200);
      const posted=result.request().postDataJSON();
      for(const [k,v] of Object.entries(filters)) assert.deepEqual(posted[k],v,k);
      const matches=(await result.json()).people.length;
      assert.ok(provider==="google" ? matches===0 : matches>0);
      const panel=page.getByRole("region",{name:"Map filters"});
      await panel.getByRole("status").filter({hasText:provider==="google"?/No researchers/:/matching research/}).waitFor();
      const saved=await context.request.get(base+"/matrix/api/chat-sessions/"+sessionId,{headers:{"x-matrix-user-token":token}});
      assert.equal(saved.status(),200);
      const {session}=await saved.json();
      assert.ok(session.messages.some(m=>m.content===question));
      assert.ok(session.messages.some(m=>m.content==="Search response 2"));
      assert.deepEqual(session.state.exploreFilters,filters);
      await panel.getByRole("button",{name:"Close filters"}).click();
      await openChat();
      await input.waitFor();
      assert.equal(await explore.count(),0,"A new chat starts with no inherited graph search");
      if(width===390) await frame.getByRole("button",{name:"Open sidebar",exact:true}).click();
      await frame.locator(".session-chip").filter({hasText:question}).click();
      await explore.waitFor();
      await send("Replace the coauthor result",{result_update:"clear"});
      assert.equal(await explore.count(),0);
      await send("Invalid restored search",{result_update:"keep",explore_filters:{author_id:"unlinked",coauthors_only:true}});
      assert.equal(await explore.count(),0);
      await send("Continue after the unusable filter",{result_update:"keep"});
      assert.equal(sentFilters.at(-1),null);
      const standalone=await context.newPage();
      await standalone.goto(base+"/matrix/?embedded=1&fresh=1");
      const solo=standalone.getByLabel("Describe the research help you need");
      await solo.fill("Standalone coauthor search");
      nextReply={result_update:"clear",explore_filters:filters};
      await standalone.getByRole("button",{name:"Send message",exact:true}).click();
      await standalone.getByText("Search response 6",{exact:true}).waitFor();
      assert.equal(await standalone.getByRole("button",{name:/Show coauthors on map/}).count(),0);
      assert.deepEqual(errors,[]);
      console.log("PASS "+provider+" "+width+"px: real coauthor filters, Graph POST 200 ("+matches+" researchers), preserved chat, guarded draft and 503, history and standalone");
      await context.close();
    }
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
