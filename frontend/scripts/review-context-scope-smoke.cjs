// Actual context dialog and composer with deterministic publication/model fixtures.
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const base=process.env.CHAT_SMOKE_BASE||'http://127.0.0.1:3100';
const papers=Array.from({length:9},(_,i)=>({work_id:`W100${i}`,title:`Fixture publication ${i+1}`,year:2025}));
(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHAT_SMOKE_CHANNEL||'chrome'});
  try{
    for(const width of [390,1280]){
      const context=await browser.newContext({viewport:{width,height:1000}}),requests=[];
      let interestRead;
      await context.route('**/api/**',async route=>{
        const path=new URL(route.request().url()).pathname;
        if(path==='/api/research-interests'){
          if(interestRead) await interestRead.promise;
          return route.fulfill({json:{topics:interestRead?['Updated research interest']:['Existing research interest']}});
        }
        if(path==='/api/author/42')return route.fulfill({json:{id:'42',name:'Fixture Researcher',affiliation:'Example Institute'}});
        if(path==='/api/author/42/details')return route.fulfill({json:{name:'Fixture Researcher',papers:[],topics:[]}});
        if(path==='/api/author/42/publications')return route.fulfill({json:{author_id:'42',papers,total:9,offset:0,limit:20,filter_options:[]}});
        if(path==='/api/context-publications/resolve'){
          const body=route.request().postDataJSON();
          return route.fulfill({json:{selected_publications:(body.references||[]).flatMap(ref=>{
            const paper=papers.find(p=>p.work_id===ref.work_id);
            return paper?[{author_id:ref.author_id,...paper}]:[];
          })}});
        }
        if(path==='/api/chat-lite'){
          requests.push(route.request().postDataJSON());
          return route.fulfill({json:{action:'agent',reply:`Scope reply ${requests.length}`,result_update:'keep',suggested_followups:[]}});
        }
        return route.fulfill({json:{topics:[],people:[],sessions:[]}});
      });
      const page=await context.newPage();
      await page.goto(base+'/?fresh=1&aid=42');
      const open=async()=>{await page.getByRole('button',{name:'Manage context',exact:true}).click();await page.getByRole('radio',{name:'Only the papers I choose'}).waitFor();};
      const send=async()=>{
        await page.getByRole('button',{name:'Close context',exact:true}).click();
        await page.getByLabel('Describe the research help you need').fill('Review my current context');
        const reply=requests.length+1;
        await page.getByRole('button',{name:'Send message',exact:true}).click();
        await page.getByText(`Scope reply ${reply}`,{exact:true}).waitFor();
        return requests.at(-1).context_choices;
      };
      await open();
      assert.ok(await page.getByRole('radio',{name:'All matching publications',exact:true}).isChecked());
      assert.equal(await page.locator('.you-note').filter({hasText:'0/8 selected'}).count(),0);
      await page.getByRole('radio',{name:'Only the papers I choose',exact:true}).check();
      await page.getByText('No profile papers in use',{exact:true}).waitFor();
      assert.equal(await page.getByRole('navigation',{name:'Publication pages'}).count(),0);
      let choices=await send();
      assert.equal(choices.publication_scope,'selected');assert.deepEqual(choices.selected_publications,[]);
      await open();
      for(let i=1;i<=9;i++)await page.getByRole('checkbox',{name:`Fixture publication ${i}`}).check();
      await page.getByText('9 selected',{exact:true}).waitFor();
      choices=await send(); assert.equal(choices.selected_publications.length,9);
      await open();
      for(let i=1;i<=9;i++)await page.getByRole('checkbox',{name:`Fixture publication ${i}`}).uncheck();
      assert.ok(await page.getByRole('radio',{name:'Only the papers I choose',exact:true}).isChecked());
      await page.getByRole('radio',{name:'All matching publications',exact:true}).check();
      choices=await send();
      assert.equal(choices.publication_scope,'eligible');assert.deepEqual(choices.selected_publications,[]);
      await open();
      interestRead=Promise.withResolvers();
      const refreshing=page.waitForRequest(req=>new URL(req.url()).pathname==='/api/research-interests');
      await page.getByRole('button',{name:'Use latest interests'}).click();
      await refreshing;
      await page.getByRole('checkbox',{name:'Use these interests'}).uncheck();
      await page.getByRole('radio',{name:'Only the papers I choose'}).check();
      await page.getByRole('checkbox',{name:'Fixture publication 1'}).check();
      interestRead.resolve();
      await page.getByText('Updated research interest',{exact:true}).waitFor();
      assert.deepEqual({
        sendInterests:await page.getByRole('checkbox',{name:'Use these interests'}).isChecked(),
        selected:await page.getByRole('radio',{name:'Only the papers I choose',exact:true}).isChecked(),
      },{sendInterests:false,selected:true});

      assert.ok(await page.getByRole('radio',{name:'Only the papers I choose',exact:true}).isChecked());
      choices=await send();
      assert.equal(choices.publication_scope,'selected');assert.deepEqual(choices.selected_publications,[{author_id:'42',work_id:'W1000'}]);
      // Closing the dialog abandons the request, including before any later conversation opens.
      await open();
      interestRead=Promise.withResolvers();
      const secondRead=page.waitForRequest(req=>new URL(req.url()).pathname==='/api/research-interests');
      await page.getByRole('button',{name:'Use latest interests'}).click();
      await secondRead;
      const aborted=page.waitForEvent('requestfailed',{predicate:req=>new URL(req.url()).pathname==='/api/research-interests'});
      await page.getByRole('button',{name:'Close context',exact:true}).click();
      await aborted;
      interestRead.resolve();
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      console.log(`PASS ${width}px: clear all/selected modes, explicit zero request, all nine publications submitted, reset and single selection`);
      await context.close();
    }
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
