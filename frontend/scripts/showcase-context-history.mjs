// Real per-conversation choices in local Postgres; the chat reply is stubbed.
import assert from 'node:assert/strict';
import {randomUUID} from 'node:crypto';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const root=process.env.GRAPH_REPO || fileURLToPath(new URL('../../../bridge2aikg/',import.meta.url));
const {chromium}=createRequire(import.meta.url)('playwright');
const graph=process.env.GRAPH_SMOKE_BASE || 'http://127.0.0.1:4173';
const chat=process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';
const {createServer}=await import(pathToFileURL(path.join(root,'node_modules/vite/dist/node/index.js')));
process.env.DATABASE_URL ||= 'postgresql://bridge2ai_dev@127.0.0.1:55432/postgres';
const dbUrl=new URL(process.env.DATABASE_URL);assert.equal(dbUrl.port,'55432');assert.ok(['127.0.0.1','localhost'].includes(dbUrl.hostname));
process.chdir(root);const server=await createServer({root,server:{middlewareMode:true,hmr:false},appType:'custom',logLevel:'error'});
const subject=`showcase-context-${randomUUID()}`,account=randomUUID(),jar=new Map(),cookies={get:k=>jar.get(k),set:(k,v)=>jar.set(k,v),delete:k=>jar.delete(k)};
let auth,sql,browser;
try {
 auth=await server.ssrLoadModule('/src/lib/server/authSession.ts');sql=(await server.ssrLoadModule('/src/lib/db.ts')).getDb();await auth.getAccountSummary(undefined);
 await sql`INSERT INTO bridge_accounts(id) VALUES(${account})`;
 await sql`INSERT INTO bridge_account_identities(account_id,provider,subject,display_name) VALUES(${account},'google',${subject},'Context showcase')`;
 await auth.createSession(cookies,new URL(graph),{provider:'google',subject,name:'Context showcase',accountId:account});
 const response=await fetch(graph+'/api/matrix/session-auth',{headers:{Cookie:`bridge_session=${jar.get('bridge_session')}`}});assert.equal(response.status,200);const token=(await response.json()).token;
 browser=await chromium.launch({headless:true,channel:process.env.CHAT_SMOKE_CHANNEL || 'chrome',args:['--disable-dev-shm-usage']});
 const context=await browser.newContext({viewport:{width:1440,height:900}});await context.addInitScript(t=>sessionStorage.setItem('matrix_user_token',t),token);
 await context.route('**/api/chat-lite',route=>route.fulfill({json:{action:'agent',reply:'Context history acceptance response.',result_update:'keep',working_context:{goal:'',requirements:[]}}}));
 const page=await context.newPage(),errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.goto(chat+'/?aid=5058469124&fresh=1',{waitUntil:'domcontentloaded'});
 await page.getByRole('button',{name:/^Explore /}).waitFor();
 const rail=page.getByRole('complementary',{name:'Chat history'});
 assert.equal(await page.getByRole('dialog',{name:'Conversation context'}).count(),0);
 assert.equal(await rail.getByText('Context',{exact:true}).count(),0);
 const open=async()=>{await page.getByRole('button',{name:'Manage context'}).click();const panel=page.getByRole('dialog',{name:'Conversation context'});await panel.getByRole('radio',{name:'All matching publications'}).waitFor();return panel;};
 let panel=await open();assert.ok(await panel.getByRole('radio',{name:'All matching publications'}).isChecked());await panel.getByRole('radio',{name:'Only the papers I choose'}).check();
 await panel.getByText('Research interests',{exact:true}).waitFor();
 const affiliationFilter=panel.getByLabel('Publication affiliation filter');
 const institution=await affiliationFilter.locator('option').nth(1).getAttribute('value');
 await affiliationFilter.selectOption(institution);
 await panel.getByRole('button',{name:'Next',exact:true}).click();await panel.getByRole('button',{name:'Previous',exact:true}).click();
 const filteredPaper=panel.locator('.you-paper-choice').filter({hasText:/PAGER/i}).first();
 const filteredResponse=page.waitForResponse(r=>new URL(r.url()).searchParams.get('q')==='PAGER' && r.ok());
 await panel.getByLabel('Search publications').fill('PAGER');await filteredResponse;
 const titleA=await filteredPaper.locator('span').innerText();await filteredPaper.getByRole('checkbox').check();await panel.getByText('1 selected',{exact:true}).waitFor();
 await panel.getByRole('button',{name:'Close context',exact:true}).click();
 async function send(text) {
   await page.getByLabel('Describe the research help you need').fill(text);
   const saved=page.waitForResponse(r=>r.url().includes('/api/chat-sessions/')&&r.request().method()==='PUT'&&r.status()===200);
   await page.getByRole('button',{name:'Send message',exact:true}).click();await saved;
 }
 await send('Showcase conversation A');
 await rail.getByRole('button',{name:'New chat',exact:true}).click();panel=await open();assert.ok(await panel.getByRole('radio',{name:'All matching publications'}).isChecked());await panel.getByRole('radio',{name:'Only the papers I choose'}).check();
 const titleB=await panel.locator('.you-paper-choice span').first().innerText();assert.notEqual(titleA,titleB);
 await panel.locator('.you-paper-choice input').first().check();await panel.getByText('1 selected',{exact:true}).waitFor();
 await panel.getByRole('button',{name:'Close context',exact:true}).click();await send('Showcase conversation B');
 const records=await sql`SELECT id,state FROM matrix_chat_sessions WHERE owner_orcid=${'account:'+account} OR owner_orcid=${'google:'+subject}`;
 assert.equal(records.length,2);const choices=records.map(r=>r.state.contextChoices.selectedPapers);assert.ok(choices.every(c=>c.length===1));assert.notEqual(choices[0][0].work_id,choices[1][0].work_id);
 assert.ok(records.some(r=>r.state.contextChoices.publicationFilters?.some(f=>f.affiliation===institution)));
 assert.ok(records.every(r=>r.state.contextChoices.publicationScope==='selected'));
 await rail.getByRole('button',{name:/^Showcase conversation A/}).click();panel=await open();await panel.getByText(/PAGER/).first().waitFor();assert.equal(await panel.getByText('1 selected',{exact:true}).count(),1);
 assert.equal(await panel.getByLabel('Publication affiliation filter').inputValue(),institution);
 await page.screenshot({path:'/tmp/showcase-context-desktop.png'});await page.setViewportSize({width:390,height:844});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:'/tmp/showcase-context-mobile.png'});
 await page.keyboard.press('Escape');assert.equal(await page.getByRole('dialog',{name:'Conversation context'}).count(),0);
 await page.reload({waitUntil:'domcontentloaded'});await page.getByRole('button',{name:'Manage context'}).click();await page.getByRole('dialog',{name:'Conversation context'}).getByText('1 selected',{exact:true}).waitFor();
 assert.deepEqual(errors,[]);console.log('PASS: conversation context starts closed, default matching publications, live searchable/paginated picker, two distinct durable selections, restored conversation, mobile fit and Escape. Chat reply stubbed; catalog, selections, auth and history are live.');
} finally {
 await browser?.close();if(auth) await auth.revokeSession(cookies);if(sql){await sql`DELETE FROM matrix_chat_sessions WHERE owner_orcid=${'account:'+account} OR owner_orcid=${'google:'+subject}`;await sql`DELETE FROM bridge_accounts WHERE id=${account}`;await sql.end({timeout:5});}await server.close();
}
