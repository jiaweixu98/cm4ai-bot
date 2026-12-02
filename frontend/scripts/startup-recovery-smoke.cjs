// Verify mounted Graph-to-Chat startup without signing in, inference or database writes.
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const base = process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';
assert(['localhost', '127.0.0.1'].includes(new URL(base).hostname));
const history = {id:'previous', title:'Previous chat', intent:'collaborator', revision:1,
  focal_author_id:'unlinked', messages:[{role:'user',content:'Earlier question'}],state:{intent:'collaborator'}};

async function test(browser, scenario) {
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    const historyTokens = [], details = [], writes = [], pageErrors = [];
    page.on('pageerror', error => pageErrors.push(error.message));
    let authorized = scenario !== 'signed-out';
    let outage = false, outageRead = 0, cookieReads = 0, malformed = scenario === 'malformed';
    // Exercise the deployment's /matrix mount on a standalone Next test server.
    await page.route('**/matrix/?*', async route => route.fulfill({
      response: await route.fetch({url:base + '/'}),
    }));
    await context.route('**/api/**', async route => {
      const req = route.request();
      const path = new URL(req.url()).pathname.replace(/^\/matrix\//, '/');
      const ok = json => route.fulfill({json});
      const fail = status => route.fulfill({status,json:{}});
      if (path === '/api/matrix/session-auth') {
        cookieReads++;
        return authorized ? ok({token:'current-cookie-token'}) : fail(401);
      }
      if (path === '/api/account') return ok({account:{identities:[{provider:'google',name:'Current account'}]}});
      if (path === '/api/research-interests') return ok({topics:[]});
      if (path.startsWith('/api/author/')) {
        details.push(path);
        return ok({author_id:'42',name:'Initial author'});
      }
      if (path === '/api/chat-sessions' && req.method() === 'GET') {
        const token = req.headers()['x-matrix-user-token'];
        historyTokens.push(token);
        if (token === 'expired') return fail(401);
        if (outage || (scenario === 'cold' && outageRead++ < 5)) return fail(502);
        return malformed ? ok({}) : ok({sessions:[history]});
      }
      if (path === '/api/chat-sessions/previous' && req.method() === 'GET') return ok({session:history});
      if (path === '/api/chat-lite' || (path.startsWith('/api/chat-sessions') && req.method() !== 'GET')) writes.push(path);
      return ok({topics:[],people:[]});
    });
    const params = new URLSearchParams({embedded:'1',auth_handoff:'1',aid:'42',seeker_name:'Initial author'});
    if (scenario !== 'missing') params.set('mx_user_token', scenario === 'signed-out' || scenario === 'expired' ? 'expired' : 'current-cookie-token');
    outage = scenario === 'persistent';
    await page.clock.install();
    await page.goto(base + '/matrix/?' + params);
    const reconnecting = page.getByText('Reconnecting to your conversations…');
    const retry = page.getByRole('button',{name:'Retry loading'});
    const composer = page.getByLabel('Describe the research help you need');
    if (scenario === 'cold') {
      await reconnecting.waitFor();
      for (const delay of [1000,2000,4000,6000,8000]) {
        const attempt = page.waitForResponse(response => new URL(response.url()).pathname === '/matrix/api/chat-sessions');
        await page.clock.runFor(delay);
        await attempt;
      }
      assert.equal(outageRead,6);
    }
    if (scenario === 'persistent') {
      await reconnecting.waitFor();
      await page.clock.fastForward(33000);
      await retry.waitFor();
      assert.equal(await composer.count(),0);
      outage = false;
      await retry.click();
    }
    if (scenario === 'malformed') {
      await retry.waitFor();
      assert.equal(await composer.count(),0);
      malformed = false;
      await retry.click();
    }
    if (scenario === 'signed-out') {
      await page.getByText(/sign-in could not be verified/).waitFor();
      assert.equal(await composer.count(),0);
      assert.deepEqual(historyTokens,['expired']);
      authorized = true;
      await retry.click();
    }
    await composer.waitFor();
    await page.getByText('Earlier question',{exact:true}).waitFor();
    assert.equal(new URL(page.url()).searchParams.has('mx_user_token'),false);
    assert(!await retry.count());
    if (['missing','expired','signed-out'].includes(scenario)) {
      assert(cookieReads > 0);
      assert.equal(historyTokens.at(-1),'current-cookie-token');
      assert.match(await page.locator('.focal-bar').innerText(), /Current account/);
    }
    if(scenario === 'cold') {assert.equal(cookieReads,0);assert.equal(details.length,1);}
    assert.deepEqual(writes,[]);
    assert.deepEqual(pageErrors,[]);
    console.log('PASS startup',scenario);
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || 'chrome'});
  try {
    for (const scenario of ['normal','cold','persistent','malformed','missing','expired','signed-out']) await test(browser,scenario);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
