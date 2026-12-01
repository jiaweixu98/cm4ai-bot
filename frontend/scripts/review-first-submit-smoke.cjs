const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const base = process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';

async function checkFirstTurn(browser, stop) {
  const context = await browser.newContext();
  let releaseSession;
  const sessionGate = new Promise(resolve => { releaseSession = resolve; });
  const calls = [];
  let creates = 0;
  try {
    await context.addInitScript(() => sessionStorage.setItem('matrix_user_token', 'fixture-token'));
    await context.route('**/api/**', async route => {
      const request = route.request();
      const path = new URL(request.url()).pathname;
      if (path === '/api/chat-sessions' && request.method() === 'POST') {
        creates++;
        await sessionGate;
        return route.fulfill({ json: { session: { ...request.postDataJSON(), id: 'test-first', revision: 1 } } });
      }
      if (path === '/api/chat-lite') {
        const body = request.postDataJSON();
        calls.push(body.user_input);
        return route.fulfill({ json: { action: 'agent', reply: 'Answer to ' + body.user_input, result_update: 'keep' } });
      }
      if (path.startsWith('/api/chat-sessions/')) {
        return route.fulfill({ json: { session: { id: 'test-first', revision: 2 } } });
      }
      return route.fulfill({ json: { sessions: [], topics: [], people: [] } });
    });
    const page = await context.newPage();
    await page.goto(base + '/?fresh=1&aid=unlinked');
    const input = page.getByRole('textbox', { name: 'Describe the research help you need' });
    await input.fill('First question');
    const creating = page.waitForRequest(request =>
      request.method() === 'POST' && new URL(request.url()).pathname === '/api/chat-sessions');
    await input.press('Enter');
    await creating;
    // Native repeated keydown can arrive before the session HTTP response.
    await page.keyboard.press('Enter');
    if (stop) await page.getByRole('button', { name: 'Stop current request' }).click();
    releaseSession();
    if (stop) await page.getByText('Stopped.', { exact: true }).waitFor();
    else await page.getByText('Answer to First question', { exact: true }).first().waitFor();
    await input.fill('Second question');
    await input.press('Enter');
    await page.getByText('Answer to Second question', { exact: true }).waitFor();
    assert.equal(creates, 1);
    assert.deepEqual(calls, stop ? ['Second question'] : ['First question', 'Second question']);
    assert.equal(await page.locator('.message-user').count(), 2);
  } finally {
    releaseSession();
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.CHAT_SMOKE_CHANNEL || undefined });
  try {
    await checkFirstTurn(browser, false);
    await checkFirstTurn(browser, true);
    console.log('PASS delayed session creation, repeated Enter, Stop, and next turn');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
