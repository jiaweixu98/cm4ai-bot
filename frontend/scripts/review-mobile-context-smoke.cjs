// Actual mobile composer and dialog; disposable HTTP fixtures, no model calls.
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const base=process.env.CHAT_SMOKE_BASE||'http://127.0.0.1:3100';
(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHAT_SMOKE_CHANNEL||'chrome'});
  try{
    for(const width of [320,390,640]){
      const context=await browser.newContext({viewport:{width,height:844}});
      await context.route('**/api/**',route=>{
        const path=new URL(route.request().url()).pathname;
        if(path==='/api/author/42')return route.fulfill({json:{id:'42',name:'Mobile Researcher',affiliation:'Example Institute'}});
        if(path==='/api/author/42/details')return route.fulfill({json:{name:'Mobile Researcher',papers:[],topics:[]}});
        if(path==='/api/author/42/publications')return route.fulfill({json:{author_id:'42',papers:[],total:0,offset:0,limit:20,filter_options:[]}});
        return route.fulfill({json:{topics:[],people:[],sessions:[]}});
      });
      const page=await context.newPage();
      await page.goto(base+'/?fresh=1&aid=42');
      const button=page.getByRole('button',{name:'Manage context',exact:true});
      await button.waitFor();
      const appearance=await button.evaluate(el=>{
        const rect=el.getBoundingClientRect(),range=document.createRange();range.selectNodeContents(el);
        const text=range.getBoundingClientRect();
        return {font:parseFloat(getComputedStyle(el).fontSize),textWidth:text.width,
          textFits:text.left>=rect.left&&text.right<=rect.right,buttonWidth:rect.width};
      });
      assert.ok(appearance.font>=12,`Visible text at ${width}px: ${JSON.stringify(appearance)}`);
      assert.ok(appearance.textWidth>40&&appearance.textFits);
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await button.click();
      await page.getByRole('dialog',{name:'Conversation context'}).waitFor();
      assert.equal(await page.locator('#chat-context-trigger').getAttribute('aria-expanded'),'true');
      await page.keyboard.press('Escape');
      assert.equal(await button.getAttribute('aria-expanded'),'false');
      console.log(`PASS ${width}px: visible, named Manage context button; dialog opens, closes and fits viewport`);
      await context.close();
    }
  }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
