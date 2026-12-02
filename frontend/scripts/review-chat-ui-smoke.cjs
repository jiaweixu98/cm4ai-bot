// Real browser/composer; fixture HTTP replies. No OAuth, model or production writes.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const base = process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';
const labels = ['Find a mentor', 'Build a team', 'Find a niche', 'Explore', 'Collaborate', 'Promote'];

(async () => {
  const browser = await chromium.launch({headless:true, ...(process.env.CHAT_SMOKE_CHANNEL ? {channel:process.env.CHAT_SMOKE_CHANNEL} : {})});
  try {
    for (const profile of ['guest', 'google-unlinked', 'orcid-linked']) {
      const context = await browser.newContext({viewport:{width:1440,height:1000}});
      if (profile !== 'guest') await context.addInitScript(() => sessionStorage.setItem('matrix_user_token','fixture-token'));
      const page = await context.newPage(), requests = [], pageErrors = [];
      let failure = false;
      page.on('pageerror', error => pageErrors.push(error.message));
      await context.route('**/api/**', async route => {
        const request = route.request(), path = new URL(request.url()).pathname;
        if (path === '/api/chat-lite') {
          const body = request.postDataJSON(); requests.push(body);
          if (failure) return route.fulfill({status:503,json:{error:'Fixture unavailable'}});
          return route.fulfill({json:{action:'agent',reply:`Fixture answer ${requests.length}.`,
            result_update:'keep',working_context:{goal:'Fixture research goal',requirements:[]},
            suggested_followups:[body.user_input,'Compare the supporting publications.','Compare the supporting publications.']}});
        }
        if (path === '/api/research-interests') return route.fulfill({json:{topics:profile==='google-unlinked'?['Single-cell biology']:[]}});
        if (path === '/api/saved-people') return route.fulfill({json:{people:[]}});
        if (path === '/api/author/42') return route.fulfill({json:{author_id:'42',name:'Fixture researcher',affiliation:'Fixture Institute'}});
        if (path.startsWith('/api/chat-sessions')) {
          if (request.method()==='GET') return route.fulfill({json:{sessions:[]}});
          const body=request.postDataJSON();
          return route.fulfill({json:{session:{id:'fixture-session',revision:1,focal_author_id:body.aid,
            messages:body.messages,state:body.state,last_message_at:new Date().toISOString()}}});
        }
        return route.fulfill({json:{}});
      });
      const open = async () => {
        requests.length=0;
        await page.goto(`${base}/?fresh=1&aid=${profile==='orcid-linked'?'42':'unlinked'}`);
        await page.getByLabel('Describe the research help you need').waitFor();
        assert.equal(await page.locator('.starter-card').count(),6);
      };
      if (profile === 'google-unlinked') {
        await open();
        await page.getByRole('button', {name:'Manage context'}).click();
        const dialog = page.getByRole('dialog', {name:'Conversation context'});
        await dialog.getByText(/No research profile linked/).waitFor();
        await dialog.getByText('Single-cell biology', {exact:true}).waitFor();
        assert.equal(await dialog.getByRole('radio').count(), 0);
        await page.keyboard.press('Escape');
      }
      if (!process.argv.includes('--ime-only')) for (const label of labels) {
        await open();
        await page.locator('.starter-card').filter({has:page.getByText(label,{exact:true})}).click();
        const prompt=await page.getByLabel('Describe the research help you need').inputValue();
        assert.ok(prompt);
        assert.doesNotMatch(prompt,/wet-lab|sepsis early-warning|pathway enrichment/);
        if(profile==='google-unlinked' && !['Explore','Promote'].includes(label)) assert.match(prompt,/Single-cell biology/);
        await page.getByRole('button',{name:'Send message',exact:true}).click();
        await page.getByText('Fixture answer 1.',{exact:true}).waitFor();
        assert.equal(requests.length,1);
        assert.equal(requests[0].user_input,prompt);
        assert.equal(await page.locator('.prompt-chip').count(),1);
        await page.getByRole('button',{name:'Compare the supporting publications.',exact:true}).click();
        await page.getByText('Fixture answer 2.',{exact:true}).waitFor();
        assert.equal(requests[1].user_input,'Compare the supporting publications.');
        assert.ok(requests[1].conversation_history.some(m=>m.role==='user'&&m.content===prompt));
        assert.equal(await page.locator('.prompt-chip').count(),0);
      }
      await open();
      const composer=page.getByLabel('Describe the research help you need');
      await composer.fill('研究方向');
      await composer.dispatchEvent('keydown',{key:'Enter',code:'Enter',isComposing:true});
      await page.waitForTimeout(150);
      assert.equal(requests.length,0,'Confirming an IME composition must not submit the chat');
      assert.equal(await composer.inputValue(),'研究方向');
      await composer.press('Enter');
      await page.getByText('Fixture answer 1.',{exact:true}).waitFor();
      assert.equal(requests.length,1);
      if (!process.argv.includes('--ime-only')) {
        failure=true;
        await composer.fill('Retry after a temporary outage');
        await page.getByRole('button',{name:'Send message',exact:true}).click();
        await page.locator('.message-assistant').filter({hasText:/error|could not|couldn't|unavailable|failed/i}).last().waitFor();
        await page.getByRole('button',{name:'Send message',exact:true}).waitFor();
        failure=false;
        await composer.fill('A new request after recovery');
        await page.getByRole('button',{name:'Send message',exact:true}).click();
        await page.getByText('Fixture answer 3.',{exact:true}).waitFor();
        await page.setViewportSize({width:390,height:844});
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      }
      assert.deepEqual(pageErrors,[]);
      await context.close();
      console.log(`PASS ${profile}: six workflows, continuation history, composition, failure recovery and mobile width (fixture APIs)`);
    }
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
