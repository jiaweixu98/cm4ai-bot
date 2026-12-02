const assert = require("node:assert/strict");
const { EventEmitter, on } = require("node:events");
const { chromium } = require("playwright");

const keys = ["mentor", "team", "niche", "coauthors", "collaborator", "audience"];
const workflows = Object.fromEntries(keys.map(key => [key, {
  description: "Generated " + key,
  question: "Which " + key + " options fit my retinal imaging research?",
}]));
const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";

async function scenario(browser, run) {
  const context = await browser.newContext();
  try {
    await context.addInitScript(() => sessionStorage.setItem("matrix_user_token", "synthetic-token"));
    const requests = new EventEmitter();
    const responses = on(requests, "request", {signal:AbortSignal.timeout(25_000)});
    let chatTurns = 0;
    await context.route("**/api/**", async route => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/api/conversation-starters") {
        const status = await new Promise(resolve => requests.emit("request", resolve));
        return route.fulfill({status, json:status === 200 ? {workflows} : {}}).catch(() => {});
      }
      if (path === "/api/chat-lite") chatTurns++;
      return route.fulfill({json:{topics:["retinal imaging"], people:[], sessions:[]}});
    });
    const page = await context.newPage();
    await page.goto(base + "/?fresh=1&aid=unlinked");
    const input = page.getByRole("textbox", {name:"Describe the research help you need"});
    const cards = page.locator(".starter-card");
    const personalize = async () => {
      await page.getByText("Personalizing questions…", {exact:true}).waitFor();
    };
    await personalize();
    await run({page, input, cards, personalize, async respond(status) {
      const {value:[complete]} = await responses.next();
      complete(status);
    }});
    assert.equal(chatTurns, 0, "Selecting a starter must never submit a turn");
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || "chrome"});
  try {
    await scenario(browser, async ({page, input, cards, respond, personalize}) => {
      await cards.nth(0).click();
      const fallback = await input.inputValue();
      assert.ok(fallback && fallback !== workflows.mentor.question);
      await respond(503);
      const retry = page.getByRole("button", {name:"Retry personalization"});
      await retry.waitFor();
      assert.equal(await input.inputValue(), fallback);
      await retry.click();
      await personalize();
      await cards.nth(1).click();
      await cards.nth(2).click();
      await respond(200);
      await page.getByText(workflows.niche.description, {exact:true}).waitFor();
      await page.waitForFunction(question => document.querySelector("textarea").value === question, workflows.niche.question, {timeout:4000});
    });
    await scenario(browser, async ({page, input, cards, respond}) => {
      await cards.nth(0).click();
      const original = await input.inputValue();
      await input.fill("My own question");
      await input.fill(original); // Undoing an edit still makes this the user's draft.
      await respond(200);
      await page.getByText(workflows.mentor.description, {exact:true}).waitFor();
      assert.equal(await input.inputValue(), original);
    });
    await scenario(browser, async ({page, input, cards, respond, personalize}) => {
      await cards.nth(0).click();
      const original = await input.inputValue();
      await page.getByRole("button", {name:"Manage context"}).click();
      await page.getByRole("checkbox", {name:"Use these interests"}).uncheck();
      await respond(200);
      await page.getByRole("button", {name:"Close context", exact:true}).click();
      await personalize();
      await respond(200);
      await page.getByText(workflows.mentor.description, {exact:true}).waitFor();
      assert.equal(await input.inputValue(), original);
    });
    await scenario(browser, async ({page, input, cards, respond, personalize}) => {
      await cards.nth(0).click();
      await page.getByRole("button", {name:"New chat", exact:true}).click();
      await page.waitForFunction(() => document.querySelector("textarea")?.value === "");
      await respond(200);
      await personalize();
      await respond(200);
      await page.getByText(workflows.mentor.description, {exact:true}).waitFor();
      assert.equal(await input.inputValue(), "", "New chat must keep an empty composer");
    });
    console.log("PASS delayed starter selection, latest choice, editable fallback, explicit retry, edit/undo, context isolation, no auto-send");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
