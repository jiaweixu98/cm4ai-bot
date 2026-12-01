// Exercise both sides of the eight-person cap using a restored directory-only selection.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
const all = Array.from({length:9},(_,i)=>({authorId:i+1,name:"Researcher "+(i+1)}));
(async()=>{
  const browser=await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL||"chrome"});
  try{
    for(const width of [390,1280]){
      const page=await browser.newPage({viewport:{width,height:900}});
      await page.addInitScript(()=>sessionStorage.setItem("matrix_user_token","local-fixture"));
      const initial=all.slice(0,8);
      const session={id:"full",title:"Selected researchers",intent:"collaborator",revision:1,focal_author_id:"unlinked",
        messages:[{role:"user",content:"Original question"}],state:{intent:"collaborator",contextPersonIds:initial.map(p=>p.authorId),graphContextPeople:[...initial].reverse()}};
      let sent;
      await page.route("**/api/**",route=>{
        const req=route.request(), url=new URL(req.url());
        let json={people:[],topics:[]};
        if(url.pathname==="/api/chat-sessions") json={sessions:[session]};
        if(url.pathname.endsWith("/chat-sessions/full")) json={session};
        if(url.pathname==="/api/people") json={people:[all[8]]};
        if(url.pathname==="/api/chat-lite"){sent=req.postDataJSON(); json={action:"agent",result_update:"keep",reply:"Received the selected people."};}
        return route.fulfill({json});
      });
      await page.goto(base+"/?aid=unlinked&session=full");
      const pickerButton=page.getByRole("button",{name:"Add people to this chat",exact:true});
      const picker=page.getByRole("dialog",{name:"Add people to this chat"});
      const chips=page.getByRole("button",{name:/^Remove Researcher \d+ from this chat$/});
      const names=()=>chips.evaluateAll(nodes=>nodes.map(n=>n.getAttribute("aria-label")));
      const addNinth=async()=>{
        await pickerButton.click();
        await picker.getByRole("searchbox").fill("researcher");
        return picker.locator(".people-picker-option").filter({hasText:"Researcher 9"}).getByRole("button",{name:"Add",exact:true});
      };
      await pickerButton.getByText("8 people").waitFor();
      const initialNames=await names();
      const capped=await addNinth();
      await capped.waitFor();
      if(await capped.isEnabled())await capped.click();
      assert.deepEqual(await names(),initialNames,"Attempting to exceed the cap removed a selected researcher");
      assert.equal(await capped.isDisabled(),true);
      await picker.getByText(/8 people selected/).waitFor();
      await page.keyboard.press("Escape");
      await page.getByRole("button",{name:"Remove Researcher 8 from this chat"}).click();
      const next=await addNinth();
      await next.click();
      await pickerButton.getByText("8 people").waitFor();
      assert.deepEqual(await names(),[...initialNames.slice(0,7),"Remove Researcher 9 from this chat"]);
      await page.getByLabel("Describe the research help you need").fill("Tell me about the selected team");
      await page.getByRole("button",{name:"Send message",exact:true}).click();
      await page.getByText("Received the selected people.").waitFor();
      assert.deepEqual(sent.context_person_ids.map(Number),[1,2,3,4,5,6,7,9]);
      await page.close();
      console.log("PASS "+width+"px: rejected ninth person preserves all eight; replacing one changes exactly one request ID");
    }
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
