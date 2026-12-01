// The latest result cards and historical replies can cite different publications.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
const source = title => ({title,source:"local_catalog",work_id:"W1",year:2025});
(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    const page = await browser.newPage();
    await page.addInitScript(()=>sessionStorage.setItem("matrix_user_token","local-citation-fixture"));
    const session={id:"sources",title:"Reading notes",revision:1,intent:"collaborator",focal_author_id:"unlinked",
      messages:[
        {role:"user",content:"My own draft cites [1]."},
        {role:"assistant",content:"Earlier note [1]."},
        {role:"assistant",content:"Documented result [1].",citations:[source("Original referenced study")]},
        {role:"assistant",content:"Reference outside the source list [2].",citations:[source("Original referenced study")]},
      ],
      state:{intent:"collaborator",candidates:[{author_id:"42",name:"Later researcher",papers:[source("Unrelated recent study")]}]},
    };
    await page.route("**/api/**",route=>{
      const path=new URL(route.request().url()).pathname;
      let json={topics:[],people:[]};
      if(path==="/api/chat-sessions") json={sessions:[session]};
      if(path.endsWith("/chat-sessions/sources")) json={session};
      if(path.endsWith("/42/details")) json={name:"Later researcher"};
      if(path.endsWith("/context-publications/resolve")) json={selected_publications:[source("Unrelated recent study")]};
      return route.fulfill({json});
    });
    const titles=text=>page.locator(".msg-p").filter({hasText:text}).locator("abbr").evaluateAll(nodes=>nodes.map(n=>n.title));
    await page.goto(base+"/?session=sources&aid=unlinked");
    await page.getByRole("article",{name:"Later researcher"}).waitFor();
    assert.deepEqual({
      historical:await titles("Earlier note"),
      userDraft:await titles("My own draft"),
      documented:await titles("Documented result"),
      outOfRange:await titles("Reference outside"),
    },{historical:[],userDraft:[],documented:["Original referenced study"],outOfRange:[]});
    await page.getByRole("button",{name:"Cited papers (1)"}).click();
    const dialog=page.getByRole("dialog",{name:"Papers cited in this chat"});
    await dialog.getByRole("listitem").filter({hasText:"Original referenced study"}).waitFor();
    assert.equal(await dialog.getByText("Unrelated recent study").count(),0);
    console.log("PASS historical sources and user-entered markers stay independent of the latest shortlist; actual citations and reading list still resolve");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
