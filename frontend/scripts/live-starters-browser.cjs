const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";

(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    const context = await browser.newContext({viewport:{width:390,height:900}});
    await context.addInitScript(() => sessionStorage.setItem("matrix_user_token", "fixture-token"));
    const topics = ["retinal imaging", "glucose forecasting"];
    const calls = [];
    const keys = ["mentor", "team", "niche", "coauthors", "collaborator", "audience"];
    const generated = Object.fromEntries(keys.map(key => [key, {
      description:"A focused "+key+" question", question:"How could we explore "+key+" with this research topic?",
    }]));
    await context.route("**/api/**", async route => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/api/conversation-starters") {
        calls.push(route.request().postDataJSON());
        if (calls.length === 1) return route.fulfill({status:503,json:{}});
        return route.fulfill({json:{workflows:generated}});
      }
      if (path === "/api/chat-lite") throw new Error("Clicking a suggestion sent a chat turn");
      return route.fulfill({json:{topics,people:[],sessions:[]}});
    });
    const page = await context.newPage();
    await page.goto(base + "/?fresh=1&aid=unlinked");
    const input = page.getByRole("textbox",{name:"Describe the research help you need"});
    const cards = page.locator(".starter-card");
    await page.getByRole("button",{name:"Retry personalization"}).waitFor();
    assert.equal(await cards.count(),6);
    await input.fill("Draft written while using the fallback");
    await page.getByRole("button",{name:"Retry personalization"}).click();
    await page.getByText(generated.mentor.description,{exact:true}).waitFor();
    assert.equal(await input.inputValue(),"Draft written while using the fallback");
    for (const [i,key] of keys.entries()) {
      await cards.nth(i).click();
      assert.equal(await input.inputValue(),generated[key].question);
      assert.ok(await input.evaluate(n => n === document.activeElement));
    }
    assert.deepEqual(calls.map(c=>c.interests),[topics,topics]);
    await context.close();
    console.log("PASS six fallback workflows, retry, generated questions, draft preservation, focus and no auto-send");
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
