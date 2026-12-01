// Drive the real sidebar against local HTTP fixtures; no inference or account writes.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const base = process.env.CHAT_SMOKE_BASE || "http://127.0.0.1:3100";
const pathOf = url => new URL(url).pathname;

(async () => {
  const browser = await chromium.launch({ headless: true, channel: process.env.CHAT_SMOKE_CHANNEL || "chrome" });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.addInitScript(() => sessionStorage.setItem("matrix_user_token", "local-fixture"));
    const sessions = new Map(["A", "B", "Mentor"].map(id => {
      const intent = id === "Mentor" ? "mentor" : "collaborator";
      return [id, { id, title: "Saved " + id, revision: 1, intent, focal_author_id: "unlinked",
        messages: [{ role: "user", content: id + " original question" }], state: { intent, searchIntent: intent },
        last_message_at: new Date().toISOString() }];
    }));
    const pending = new Map();
    const requests = [];
    function delayNext(path) {
      const started = Promise.withResolvers();
      const resume = Promise.withResolvers();
      const ended = new Promise(resolve => {
        function finish(request) {
          if (pathOf(request.url()) !== path) return;
          page.off("requestfailed", finish);
          page.off("requestfinished", finish);
          resolve();
        }
        page.on("requestfailed", finish);
        page.on("requestfinished", finish);
      });
      pending.set(path, { started, resume });
      return { started: started.promise, async finish(status = 200) {
        resume.resolve(status);
        await ended;
        // Let fetch and React apply the released response before checking the visible chat.
        await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
      }};
    }
    await page.route("**/api/**", async route => {
      const request = route.request(), path = pathOf(request.url());
      const id = path.split("/").at(-1), method = request.method();
      requests.push(method + " " + path);
      const delayed = pending.get(path);
      let status = 200;
      if (delayed) {
        pending.delete(path);
        delayed.started.resolve();
        status = await delayed.resume.promise;
      }
      let json;
      if (status !== 200) json = { error: "Temporary fixture failure" };
      else if (path === "/api/chat-sessions") json = { sessions: [...sessions.values()] };
      else if (path.startsWith("/api/chat-sessions/")) {
        if (method === "PUT") Object.assign(sessions.get(id), request.postDataJSON());
        json = { session: sessions.get(id) };
      } else if (path === "/api/chat-lite") json = { action: "agent", reply: "Local reply" };
      else json = { topics: [], people: [] };
      await route.fulfill({ status, json });
    });

    const input = page.getByRole("textbox", { name: "Describe the research help you need" });
    const choose = id => page.locator(".session-chip").filter({ hasText: "Saved " + id }).click();
    const visible = id => page.getByText(id + " original question", { exact: true }).waitFor();
    async function checkDraft(id, text) {
      assert.equal(await page.locator(".session-chip.active .session-chip-title").innerText(), "Saved " + id);
      assert.equal(await input.inputValue(), text);
    }
    const readA = () => delayNext("/api/chat-sessions/A");
    await page.goto(base + "/?aid=unlinked&fresh=1");

    let delayed = readA();
    await choose("A");
    await delayed.started;
    await choose("B");
    await visible("B");
    await input.fill("Draft belongs to B");
    await delayed.finish();
    await checkDraft("B", "Draft belongs to B");

    delayed = readA();
    await choose("A");
    await delayed.started;
    await choose("B"); // The current chat is the most recent choice, too.
    await delayed.finish(503);
    await checkDraft("B", "Draft belongs to B");
    assert.equal(await page.getByText("Could not load that chat.", { exact: true }).count(), 0);

    // Each retry requests A again. The current B draft survives repeated failures.
    const beforeRetry = requests.length;
    const retry = page.getByRole("button", { name: "Try again", exact: true });
    for (const attempt of ["select", "retry"]) {
      delayed = readA();
      if (attempt === "select") await choose("A");
      else await retry.click();
      await delayed.started;
      await delayed.finish(503);
      await retry.waitFor();
      await checkDraft("B", "Draft belongs to B");
    }
    await retry.click();
    await visible("A");
    assert.deepEqual(requests.slice(beforeRetry).filter(item => item.startsWith("GET /api/chat-sessions")),
      Array(3).fill("GET /api/chat-sessions/A"));
    assert.equal(await input.inputValue(), "");
    await choose("B");
    await visible("B");

    delayed = delayNext("/api/research-interests");
    await page.getByRole("button", { name: "New chat", exact: true }).click();
    await delayed.started;
    await choose("A");
    await visible("A");
    await input.fill("Draft belongs to A");
    await delayed.finish();
    await checkDraft("A", "Draft belongs to A");

    // B's pending read must never accept a question drafted in A.
    const requestCount = requests.length;
    delayed = delayNext("/api/chat-sessions/B");
    await choose("B");
    await delayed.started;
    await page.getByRole("status").filter({ hasText: "Opening chat" }).waitFor();
    assert.equal(await input.count(), 0, "The previous composer is not interactive");
    assert.equal(await page.getByRole("button", { name: "Send message" }).count(), 0);
    await page.locator("textarea.chat-input").dispatchEvent("keydown", { key: "Enter" });
    await delayed.finish();
    await visible("B");
    assert.equal(requests.slice(requestCount).includes("POST /api/chat-lite"), false);
    assert.deepEqual(sessions.get("B").messages.map(m => m.content), ["B original question"]);
    await choose("A");
    await visible("A");
    await input.fill("Draft belongs to A");

    const generation = delayNext("/api/chat-lite");
    await input.press("Enter");
    await generation.started;
    await choose("B");
    await page.getByRole("button", { name: "Keep going", exact: true }).click();
    assert.equal(await page.locator(".session-chip.active .session-chip-title").innerText(), "Saved A");
    await choose("B");
    delayed = delayNext("/api/chat-sessions/B");
    await page.getByRole("button", { name: "Switch", exact: true }).click();
    await delayed.started;
    await choose("A");
    await delayed.finish();
    await generation.finish();
    assert.equal(await page.locator(".session-chip.active .session-chip-title").innerText(), "Saved A");

    // The old document remains visible until a cross-intent navigation receives headers.
    // Reselecting A during that interval should keep the current document and draft.
    await input.fill("Keep A when a different mode is slow");
    const nextDocument = url => url.searchParams.get("session") === "Mentor";
    const started = Promise.withResolvers(), released = Promise.withResolvers();
    await page.route(nextDocument, async route => {
      started.resolve();
      await released.promise;
      await route.continue();
    }, { times: 1 });
    const aBox = await page.locator(".session-chip.active").boundingBox();
    const mentorBox = await page.locator(".session-chip").filter({ hasText: "Saved Mentor" }).boundingBox();
    await page.mouse.click(mentorBox.x + 5, mentorBox.y + 5);
    await started.promise;
    const aborted = page.waitForEvent("requestfailed", req => nextDocument(new URL(req.url())));
    await page.mouse.click(aBox.x + 5, aBox.y + 5);
    released.resolve();
    await aborted;
    await checkDraft("A", "Keep A when a different mode is slow");
    await choose("Mentor");
    await visible("Mentor");
    assert.equal(new URL(page.url()).searchParams.get("intent"), "mentor");
    await page.getByRole("button", { name: "New chat", exact: true }).click();
    await page.getByRole("heading", { name: "What should we work on?" }).waitFor();
    assert.equal(await input.inputValue(), "");
    // A failed mobile read opens the overlay to expose Retry. Success must reveal
    // the composer without changing the user's saved desktop sidebar preference.
    const preference = () => page.evaluate(() => sessionStorage.getItem("matrix_history_rail"));
    await page.evaluate(() => sessionStorage.setItem("matrix_history_rail", "open"));
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(base + "/?aid=unlinked&session=A");
    await visible("A");
    const openSidebar = page.getByRole("button", { name: "Open sidebar", exact: true });
    if (await openSidebar.isVisible()) await openSidebar.click();
    for (const action of [() => choose("B"), () => retry.click()]) {
      delayed = delayNext("/api/chat-sessions/B");
      await action();
      await delayed.started;
      await delayed.finish(503);
      await retry.waitFor();
      assert.equal(await page.locator(".history-rail.is-overlay").count(), 1);
    }
    await retry.click();
    await visible("B");
    assert.equal(await page.locator(".rail-scrim").count(), 0);
    await input.click();
    await input.fill("Continue on the phone");
    assert.equal(await preference(), "open");
    await openSidebar.click();
    await choose("Mentor");
    await visible("Mentor");
    assert.equal(await page.locator(".rail-scrim").count(), 0);
    await openSidebar.click();
    await choose("B");
    await visible("B");
    assert.equal(await page.locator(".rail-scrim").count(), 0);

    await page.setViewportSize({ width: 1280, height: 860 });
    const rail = page.getByRole("complementary", { name: "Chat history" });
    await rail.getByRole("button", { name: "Close sidebar" }).waitFor();
    delayed = readA();
    await choose("A");
    await delayed.started;
    await delayed.finish(503);
    await retry.waitFor();
    delayed = readA();
    await retry.click();
    await delayed.started;
    await rail.getByRole("button", { name: "Close sidebar" }).click();
    await delayed.finish();
    await visible("A");
    await rail.getByRole("button", { name: "Open sidebar" }).waitFor();
    assert.equal(await preference(), "closed");
    await page.setViewportSize({ width: 390, height: 844 });
    const overlay = page.locator(".history-rail.is-overlay");
    await overlay.getByRole("button", { name: "Close sidebar" }).click();
    await page.locator(".sidebar-toggle").click();
    await choose("B");
    await visible("B");
    assert.equal(await preference(), "closed");
    await page.setViewportSize({ width: 1280, height: 860 });
    await rail.getByRole("button", { name: "Open sidebar" }).waitFor();
    console.log("PASS repeated mobile retry, tappable composer and preserved desktop sidebar preferences.");
    assert.deepEqual(errors, []);
    console.log("PASS latest selection, reselect, failed stale read, new-chat overlap, blocked cross-chat submits, detail retry after repeated failures, busy confirmation and cross-intent navigation.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
