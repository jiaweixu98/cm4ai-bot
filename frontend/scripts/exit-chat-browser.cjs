const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
const wrapper = `<!doctype html><meta name="viewport" content="width=device-width"><style>body{margin:0}iframe{width:100%;height:85vh;border:0}</style>
<button id="back" onclick="document.querySelector('iframe').contentWindow.postMessage({type:'bridge2ai-request-close'},location.origin)">Back to graph</button>
<iframe src="/?fresh=1&embedded=1&aid=unlinked"></iframe><script>
window.log=[]; addEventListener('message',e=>{if(e.source===document.querySelector('iframe').contentWindow)log.push(e.data.type==='bridge2ai-close-status'?e.data.state:e.data.type)});
</script>`;

(async()=>{
  const browser=await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL||"chrome"});
  try{
    for(const scenario of ["clean","draft","attachment","active"]){
      const ctx=await browser.newContext({viewport:{width:390,height:840}});
      try {
        const pending=Promise.withResolvers();
        let failWrite=false;
        const writes=[];
        await ctx.addInitScript(()=>sessionStorage.setItem("matrix_user_token","qa-test-token"));
        await ctx.route("**/exit-test",r=>r.fulfill({contentType:"text/html",body:wrapper}));
        await ctx.route("**/api/**",async r=>{
          const req=r.request(),path=new URL(req.url()).pathname;
          let json={};
          if(path==="/api/attachment-text") json={text:"Extracted notes",title:"notes"};
          if(path==="/api/chat-lite") { await pending.promise; json={action:"agent",reply:"Reply completed"}; }
          if(path.startsWith("/api/chat-sessions")){
            if(req.method()==="GET")json={sessions:[]};
            else {
              const body=req.postDataJSON();
              if(req.method()==="PUT" && failWrite) return r.fulfill({status:503,json:{}});
              writes.push(body.messages);json={session:{...body,id:"qa-session",revision:writes.length}};
            }
          }
          await r.fulfill({json}).catch(()=>{});
        });
        const p=await ctx.newPage();p.setDefaultTimeout(10000);
        await p.goto(base+"/exit-test");
        const f=p.frameLocator("iframe"),input=f.getByRole("textbox",{name:"Describe the research help you need"});
        await input.waitFor();
        const back=p.getByRole("button",{name:"Back to graph"});
        const wait=state=>p.waitForFunction(s=>window.log.includes(s),state);
        await wait("bridge2ai-request-saved");
        if(scenario==="draft") await input.fill("My unsent research note");
        if(scenario==="attachment"){
          await f.locator('input[type="file"]').setInputFiles({name:"notes.txt",mimeType:"text/plain",buffer:Buffer.from("A research note")});
          await f.locator(".attach-chip").first().waitFor();
        }
        if(scenario==="active"){
          await input.fill("Find a researcher");await input.press("Enter");
          await f.getByRole("button",{name:"Stop current request"}).waitFor();
        }
        await back.click();
        if(scenario!=="clean"){
          await wait("review");
          const dialog=f.getByRole("dialog",{name:"Return to the graph?"});
          await dialog.waitFor();
          assert.ok(await dialog.getByRole("button",{name:"Keep chatting"}).evaluate(el=>el===document.activeElement));
          await dialog.getByRole("button",{name:"Keep chatting"}).press("Escape");
          await wait("cancelled");
          assert.ok(!await dialog.isVisible());
          if(scenario==="draft")assert.equal(await input.inputValue(),"My unsent research note");
          if(scenario==="attachment")assert.ok(await f.locator(".attach-chip").first().isVisible());
          if(scenario==="active")assert.ok(await f.getByRole("button",{name:"Stop current request"}).isVisible());
          assert.ok(!await p.evaluate(()=>log.includes("bridge2ai-return-to-graph")));
          await back.click();await dialog.waitFor();
          if(scenario==="active")failWrite=true;
          await dialog.getByRole("button",{name:/Discard draft and leave|Stop and leave/i}).click();
        }
        if(scenario==="active"){
          await wait("bridge2ai-close-failed");
          assert.ok(!await p.evaluate(()=>log.includes("bridge2ai-return-to-graph")));
          failWrite=false; await back.click();
        }
        await wait("bridge2ai-return-to-graph");
        assert.ok(await p.evaluate(()=>log.includes("saving")));
        if(scenario==="active"){
          const messages=writes.at(-1);assert.ok(messages.some(m=>m.role==="user"&&m.content==="Find a researcher"));
          assert.ok(messages.some(m=>m.role==="assistant"&&m.stopped));
        }
        pending.resolve();
        console.log("PASS embedded exit",scenario);
      }finally{await ctx.close();}
    }
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
