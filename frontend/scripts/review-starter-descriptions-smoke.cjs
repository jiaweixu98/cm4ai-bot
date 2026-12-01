const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const base=process.env.CHAT_SMOKE_BASE||'http://127.0.0.1:3100';
(async()=>{
 const browser=await chromium.launch({headless:true,channel:process.env.CHAT_SMOKE_CHANNEL||'chrome'});
 try{
  for(const width of [390,1366])for(const personalized of [false,true]){
   const context=await browser.newContext({viewport:{width,height:1000}});
   await context.addInitScript(()=>sessionStorage.setItem('matrix_user_token','fixture-token'));
   await context.route('**/api/**',route=>route.fulfill({json:{topics:personalized?['Genomic methods '.repeat(12),'Cellular imaging '.repeat(10),'Clinical research '.repeat(10)]:[],people:[],sessions:[]}}));
   const page=await context.newPage();await page.goto(base+'/?fresh=1&aid=unlinked');
   await page.getByLabel('Describe the research help you need').waitFor();
   const text=await page.locator('.starter-prompt').evaluateAll(nodes=>nodes.map(node=>({
    text:node.textContent.trim(),height:node.clientHeight,content:node.scrollHeight,
    width:node.clientWidth,contentWidth:node.scrollWidth,clamp:getComputedStyle(node).webkitLineClamp,
   })));
   assert.equal(text.length,6);assert.equal(new Set(text.map(x=>x.text)).size,6);
   for(const item of text){assert.ok(item.text.endsWith('.'));assert.ok(item.content<=item.height+1&&item.contentWidth<=item.width+1,JSON.stringify(item));assert.equal(item.clamp,'none');}
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   await page.locator('.starter-card').filter({has:page.getByText('Find a mentor',{exact:true})}).click();
   const prompt=await page.getByLabel('Describe the research help you need').inputValue();
   assert.ok(prompt.length>text[0].text.length);
   if(personalized)assert.match(prompt,/Genomic methods/);
   console.log(`PASS ${width}px ${personalized?'long interests':'unset interests'}: six complete descriptions and editable personalized prompt`);
   await context.close();
  }
 }finally{await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
