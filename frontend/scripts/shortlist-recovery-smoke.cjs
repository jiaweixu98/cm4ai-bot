// Open saved conversations in Chrome with deterministic catalog failures and session writes.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
const initial = (id, name) => ({
  id, title: "Saved " + id, revision: 1, intent: "collaborator", focal_author_id: "unlinked",
  messages: [{role:"user",content:"Find a collaborator for " + id}, {role:"assistant",content:"Your shortlist for " + id,hasResults:true}],
  state: {intent:"collaborator",searchIntent:"collaborator",candidates:[{
    author_id:id === "A" ? "42" : "43", name, papers:[{work_id:"W1",title:"Shared study",year:2025}]
  }]},
});
(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    const page = await browser.newPage();
    await page.addInitScript(() => sessionStorage.setItem("matrix_user_token","local-shortlist-fixture"));
    let status = 503, removed = false, waiting = null;
    const chats = new Map([["A",initial("A","A researcher")],["B",initial("B","B researcher")]]);
    const turns = [];
    const writes = [];
    await page.route("**/api/**", async route => {
      const req=route.request(), path=new URL(req.url()).pathname;
      let json={topics:[],people:[]};
      if(path === "/api/chat-sessions") json={sessions:[...chats.values()]};
      else if(path.startsWith("/api/chat-sessions/")) {
        const id=path.split("/").at(-1), chat=chats.get(id);
        if(req.method()==="PUT") {
          Object.assign(chat,req.postDataJSON(),{revision:chat.revision+1});
          writes.push([id,chat.state.candidates?.length]);
        }
        json={session:chat};
      } else if(path.endsWith("/details")) json={name:path.includes("/42/") ? "A researcher" : "B researcher"};
      else if(path === "/api/context-publications/resolve") {
        const {author_id}=req.postDataJSON();
        if(author_id==="42") {
          if(waiting) { const gate=waiting; waiting=null; gate.started.resolve(); await gate.release.promise; }
          if(status!==200) return route.fulfill({status,json:{detail:"Temporary catalog outage"}});
        }
        json={selected_publications:author_id==="42" && removed?[]:[{author_id,work_id:"W1",title:"Shared study",year:2025}]};
      } else if(path === "/api/chat-lite") {
        turns.push(req.postDataJSON());
        json={action:"agent",result_update:"keep",reply:"Received "+turns.length};
      }
      return route.fulfill({json});
    });
    const choose=id=>page.locator(".session-chip").filter({hasText:"Saved "+id}).click();
    const retry=page.getByRole("button",{name:"Retry shortlist"});
    const send=async text=>{
      const number=turns.length+1;
      await page.getByLabel("Describe the research help you need").fill(text);
      await page.getByRole("button",{name:"Send message",exact:true}).click();
      await page.getByText("Received "+number,{exact:true}).waitFor();
    };
    await page.goto(base+"/?aid=unlinked&fresh=1");
    const outage=page.waitForResponse(r=>r.url().endsWith("/api/context-publications/resolve") && r.status()===503);
    await choose("A");
    await outage;
    await page.getByText("Your shortlist for A",{exact:true}).waitFor();
    const saveWithReply=page.waitForResponse(r=>r.request().method()==="PUT" && r.request().postDataJSON().messages?.some(m=>m.content==="Received 1"));
    await send("Continue despite the catalog outage");
    await page.waitForFunction(()=>document.body.textContent.includes("Received 1"));
    // A successful autosave following the failed read must retain its candidate.
    await saveWithReply;
    assert.deepEqual(chats.get("A").state.candidates.map(p=>p.author_id),["42"],"A catalog read failed; its saved shortlist must survive");
    assert.deepEqual(turns[0].search_results,[]);
    await retry.waitFor();
    status=200;
    const gate={started:Promise.withResolvers(),release:Promise.withResolvers()};
    waiting=gate;
    await retry.click();
    await gate.started.promise;
    await choose("B");
    await page.getByRole("article",{name:"B researcher"}).waitFor();
    gate.release.resolve();
    assert.equal(await page.getByRole("article",{name:"A researcher"}).count(),0);
    await choose("A");
    await page.getByRole("article",{name:"A researcher"}).waitFor();
    await send("Discuss that researcher");
    assert.deepEqual(turns.at(-1).search_results.map(p=>p.author_id),["42"]);
    await choose("B");
    removed=true;
    const prune=page.waitForResponse(r=>r.request().method()==="PUT" && r.url().endsWith("/A") && r.request().postDataJSON().state.candidates.length===0);
    await choose("A");
    await page.waitForFunction(()=>document.body.textContent.includes("Your shortlist for A"));
    // A successful, authoritative empty result is allowed to remove stale evidence.
    await prune;
    assert.equal(await page.getByRole("article",{name:"A researcher"}).count(),0);
    assert.ok(writes.some(([id,n])=>id==="A" && n===0));
    console.log("PASS transient failure, persisted shortlist, scoped retry, navigation, verified follow-up and removed evidence");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
