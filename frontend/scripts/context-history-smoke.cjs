// Run against local Next with NODE_PATH pointing to an installed Playwright package.
// All application APIs are mocked. No model, database, or retrieval calls are made.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

const BASE = process.env.CHAT_SMOKE_BASE || process.env.MATRIX_BASE || "http://127.0.0.1:3100";
const SHOTS = process.env.MATRIX_SHOTS || "";
const shot = (page, name) => (SHOTS ? page.screenshot({ path: `${SHOTS}/matrix-${name}.png`, fullPage: false }) : Promise.resolve());

const now = Date.now();
const summaries = [
  {
    id: "mentor-old",
    title: "Older mentor chat",
    intent: "mentor",
    last_message_at: new Date(now - 60_000).toISOString(),
  },
  {
    id: "team-old",
    title: "Earlier team chat",
    intent: "collaborator",
    last_message_at: new Date(now - 120_000).toISOString(),
  },
];

function fullSession(id) {
  const summary = summaries.find((item) => item.id === id);
  return {
    ...summary,
    messages: [{ role: "user", content: "Existing question", at: now - 60_000 }],
    state: {
      intent: summary.intent,
      searchIntent: summary.intent,
      phase: "idle",
      contextChoices: { samePlace: false, recentYears: 0, paperScope: "profile", paperTitles: [] },
    },
  };
}

(async () => {
  const browser = await chromium.launch({ headless: true, channel: process.env.CHAT_SMOKE_CHANNEL || 'chrome', args: ["--disable-dev-shm-usage"] });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: "light" });
    const capture = { listUrls: [], chats: [], puts: [] };
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.addInitScript(() => sessionStorage.setItem("matrix_user_token", "mock-only"));
    await page.route("**/api/**", async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      const data = request.postDataJSON() || {};
      let payload = {};

      if (url.pathname === "/api/chat-sessions" && request.method() === "GET") {
        capture.listUrls.push(url.toString());
        payload = { sessions: summaries };
      } else if (url.pathname.startsWith("/api/chat-sessions/") && request.method() === "GET") {
        payload = { session: fullSession(url.pathname.split("/").at(-1)) };
      } else if (url.pathname.startsWith("/api/chat-sessions/") && request.method() === "PUT") {
        capture.puts.push(data);
        const id = url.pathname.split("/").at(-1);
        payload = { session: { ...fullSession(id), ...data, id, title: data.messages?.[0]?.content || "Chat", last_message_at: new Date().toISOString() } };
      } else if (url.pathname === "/api/chat-sessions" && request.method() === "POST") {
        payload = { session: { ...data, id: "new-chat", title: "Draft chat", last_message_at: new Date().toISOString(), intent: data.state?.intent } };
      } else if (url.pathname === "/api/author/42") {
        payload = { author_id: "42", name: "Avery Researcher", affiliation: "Example University", papers: [] };
      } else if (url.pathname === "/api/author/42/details") {
        payload = {
          author_id: "42",
          name: "Avery Researcher",
          affiliation: "Example University",
          topics: ["Clinical informatics", "Data standards"],
          mesh: ["Electronic Health Records"],
          papers: [
            { Title: "Clinical data standards", PubYear: 2025 },
            { Title: "Portable phenotyping", PubYear: 2024 },
            { Title: "Health data quality", PubYear: 2023 },
          ],
        };
      } else if (url.pathname === "/api/author/42/publications") {
        payload={author_id:'42',total:3,papers:[{work_id:'W1',title:'Clinical data standards',year:2025},{work_id:'W2',title:'Portable phenotyping',year:2024},{work_id:'W3',title:'Health data quality',year:2023}]};
      } else if(url.pathname === '/api/context-publications/resolve') {
        payload={selected_publications:(data.references || []).map(p=>({...p,title:p.work_id==='W1'?'Clinical data standards':p.work_id==='W2'?'Portable phenotyping':'Health data quality'}))};
      } else if (url.pathname === "/api/chat-lite") {
        capture.chats.push(data);
        payload = { action: "chat", reply: "I will use that context for this conversation." };
      }
      await route.fulfill({ json: payload });
    });

    await page.goto(`${BASE}/?aid=42&intent=mentor&embedded=1&fresh=1`, { waitUntil: "networkidle", timeout: 45_000 });
    await page.getByText("What should we work on?", { exact: true }).waitFor();
    assert.equal(capture.listUrls.length, 1);
    const historyUrl = new URL(capture.listUrls[0]);
    assert.equal(historyUrl.searchParams.has("aid"), false);
    assert.equal(historyUrl.searchParams.has("intent"), false);
    assert.equal(await page.getByText("Older mentor chat", { exact: true }).count(), 1);
    assert.equal(await page.getByText("Earlier team chat", { exact: true }).count(), 1);

    const manage = page.getByRole('button', { name: 'Manage context', exact: true });
    const panel = page.getByRole('dialog', { name: 'Conversation context' });
    const composer = page.getByLabel('Describe the research help you need');
    const actions = page.locator('.chat-action-group');
    assert.equal(await actions.getByRole('button', {name: 'Manage context'}).count(), 1);
    assert.equal(await actions.getByRole('button', {name: 'Attach research context files'}).count(), 1);
    assert.equal(await actions.getByRole('button', {name: 'Add people to this chat'}).count(), 1);
    await composer.fill('A draft I am still writing');
    const messageWidth = await page.locator('.chat-messages').evaluate(el => el.clientWidth);
    await manage.focus();
    await page.keyboard.press('Enter');
    await panel.waitFor();
    assert.ok(await panel.evaluate(el => el.matches(':modal')));
    assert.equal(await page.locator('.chat-messages').evaluate(el => el.clientWidth), messageWidth);
    assert.ok(await panel.getByRole('button', {name: 'Close context'}).evaluate(el => el === document.activeElement));
    for (let index = 0; index < 12; index++) {
      await page.keyboard.press('Tab');
      assert.ok(await panel.evaluate(el => document.activeElement === document.body || el.contains(document.activeElement)));
    }
    await page.keyboard.press('Escape');
    await panel.waitFor({state: 'detached'});
    assert.ok(await manage.evaluate(el => document.activeElement === el));
    assert.equal(await composer.inputValue(), 'A draft I am still writing');
    await manage.click();
    await panel.waitFor();
    await page.mouse.click(4, 4);
    await panel.waitFor({state: 'detached'});
    assert.equal(await composer.inputValue(), 'A draft I am still writing');
    await composer.fill('');

    await page.getByText("Older mentor chat", { exact: true }).click();
    await page.getByText("Existing question", { exact: true }).waitFor();
    await page.waitForTimeout(1_000);
    assert.equal(capture.puts.length, 0, "opening a chat must not save it");

    const rail = page.getByRole("complementary", { name: "Chat history" });
    assert.equal(await rail.getByText('Context',{exact:true}).count(),0);
    assert.equal(await page.getByRole('dialog',{name:'Conversation context'}).count(),0);
    await page.getByRole('button',{name:'Manage context'}).click();
    await panel.getByRole('button',{name:'Avery Researcher',exact:true}).waitFor();
    await panel.getByText('Example University',{exact:true}).waitFor();
    await panel.getByText('Profile topics',{exact:true}).click();
    await panel.getByText('Clinical informatics · Data standards',{exact:true}).waitFor();
    assert.match(await panel.getByRole('group', {name:'Profile publications'}).getAttribute('aria-describedby'), /profile-publication-help/);
    await panel.getByText(/ask to search the catalog for other publications/i).waitFor();
    const allPapers = panel.getByRole('radio',{name:'All matching publications'});
    assert.equal(await allPapers.isChecked(),true,'legacy profile scope includes eligible papers');
    await panel.getByRole('radio',{name:'Only the papers I choose'}).check();
    await panel.locator('.you-paper-choice').first().waitFor();
    assert.equal(await panel.locator('.you-paper-choice').count(),3);
    await panel.locator('.you-paper-choice input').first().check();
    await panel.getByText('1 selected',{exact:true}).waitFor();
    await shot(page,'desktop-context');
    await panel.getByRole('button',{name:'Close context'}).click();

    assert.equal(await manage.getAttribute('aria-describedby'), 'chat-context-count');
    await page.getByText('1 profile paper selected', {exact:true}).waitFor({state:'attached'});
    await page.locator(".chat-input").fill("Use my profile and focus settings");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    await page.getByText("I will use that context for this conversation.", { exact: true }).waitFor();
    const sent = capture.chats.at(-1).context_choices;
    assert.equal(sent.same_place, false);
    assert.equal(sent.recent_years, 0);
    assert.equal(sent.paper_scope, "chosen");
    assert.deepEqual(sent.paper_titles, []);
    assert.deepEqual(sent.selected_publications, [{author_id:'42',work_id:'W1'}]);
    await page.waitForTimeout(1_000);
    assert(capture.puts.length > 0, "a changed conversation should save");

    await page.setViewportSize({width:390,height:844});
    await page.waitForTimeout(250);
    await page.keyboard.press('Escape');
    await page.getByRole('button',{name:'Manage context'}).click();
    await panel.getByText('1 selected',{exact:true}).waitFor();
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await shot(page,'mobile-context');
    await page.keyboard.press('Escape');
    assert.equal(await panel.count(),0,'Escape closes the context dialog');
    await page.getByRole('button',{name:'Open sidebar'}).click();
    await rail.getByText('Earlier team chat',{exact:true}).waitFor();
    await page.keyboard.press('Escape');
    assert.equal(await rail.count(),0,'Escape closes the mobile history rail');

    // In an iframe the native modal alone can let Tab reach Graph's controls.
    await page.route('**/context-dialog-host', route => route.fulfill({
      contentType:'text/html',
      body:'<button>Back to graph</button><iframe title="Ask TalentKG" style="width:95vw;height:80vh" src="/?aid=42&fresh=1"></iframe><button>Account</button>'
    }));
    await page.setViewportSize({width:1440, height:900});
    await page.goto(BASE + '/context-dialog-host');
    const chat = page.frameLocator('iframe');
    const inFrameTrigger = chat.getByRole('button', {name:'Manage context'});
    await inFrameTrigger.click();
    const inFrameDialog = chat.getByRole('dialog', {name:'Conversation context'});
    const close = inFrameDialog.getByRole('button', {name:'Close context'});
    const last = inFrameDialog.getByText('Profile topics', {exact:true});
    await last.waitFor();
    await close.focus();
    await page.keyboard.press('Shift+Tab');
    assert.ok(await last.evaluate(el => el === document.activeElement && document.hasFocus()), 'Reverse Tab stays inside Chat');
    await page.keyboard.press('Tab');
    assert.ok(await close.evaluate(el => el === document.activeElement && document.hasFocus()), 'Forward Tab stays inside Chat');
    await page.keyboard.press('Escape');
    await inFrameDialog.waitFor({state:'detached'});
    assert.ok(await inFrameTrigger.evaluate(el => el === document.activeElement && document.hasFocus()), 'Focus returns to the composer');

    assert.deepEqual(errors, []);
    console.log("PASS: owner-wide history, unchanged-open guard, legacy publication scope migration, explicit paper request, changed-chat save, composer dialog accessibility, draft retention and mobile history.");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
