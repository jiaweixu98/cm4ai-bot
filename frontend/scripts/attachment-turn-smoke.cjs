const assert = require("node:assert/strict");
const { chromium } = require("playwright");

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL, headless: true });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(6500);
    await page.addInitScript(() => sessionStorage.setItem("matrix_user_token", "attachment-test"));
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    const chats = [];
    const reads = new Map();
    const searches = [];
    const searchRelease = deferred();
    const history = {
      id: "saved", title: "Saved discussion", revision: 1, intent: "collaborator",
      messages: [{ role: "user", content: "Saved question" }], state: {},
    };
    await page.route("**/api/**", async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname;
      const data = req.postDataJSON() || {};
      if (path === "/api/attachment-text") {
        const read = reads.get(data.filename);
        const response = await read.response.promise;
        await route.fulfill(response);
        read.finished.resolve();
        return;
      }
      let json = {};
      if (path === "/api/chat-lite") {
        chats.push({ text: data.user_input, attached: data.attached_context });
        json = data.user_input.startsWith("Plan a search")
          ? { action: "search", query: "Research collaboration" }
          : { action: "agent", result_update: "keep", reply: "Received " + data.user_input,
              suggested_followups: ["Which paper should I read first?"] };
      } else if (path === "/api/search-people") {
        searches.push(data);
        await searchRelease.promise;
        json = { candidates: [] };
      } else if (path === "/api/chat-sessions" && req.method() === "GET") {
        json = { sessions: [history] };
      } else if (path.startsWith("/api/chat-sessions")) {
        json = { session: path.endsWith("/saved") ? history : { ...data, id: "current", revision: 1 } };
      } else if (path.startsWith("/api/author/42")) {
        json = { author_id: "42", name: "Researcher", topics: [], papers: [] };
      }
      await route.fulfill({ json });
    });

    const input = page.getByRole("textbox", { name: "Describe the research help you need" });
    const send = page.getByRole("button", { name: "Send message", exact: true });
    const upload = page.locator('input[type="file"]');
    const cancel = page.getByRole("button", { name: "Cancel reading" });
    const reply = (question) => page.getByText("Received " + question, { exact: true }).waitFor();
    async function beginRead(filename) {
      const read = { response: deferred(), finished: deferred() };
      reads.set(filename, read);
      const started = page.waitForRequest((req) => new URL(req.url()).pathname === "/api/attachment-text");
      await Promise.all([started,
        upload.setInputFiles({ name: filename, mimeType: "application/pdf", buffer: Buffer.from("fixture") }),
      ]);
      await cancel.waitFor();
      return async (text, status = 200) => {
        read.response.resolve({ status, json: { text } });
        await read.finished.promise;
      };
    }

    await page.goto((process.env.TEST_CHAT || "http://127.0.0.1:3100") + "/?aid=42&intent=collaborator&fresh=1");
    await input.fill("Read the first draft");
    const first = await beginRead("first.pdf");
    assert(await send.isDisabled());
    assert(await input.isEditable());
    await input.press("Enter");
    await input.press("Control+Enter");
    await input.press("Meta+Enter");
    assert.equal(await input.inputValue(), "Read the first draft");
    assert.equal(chats.length, 0);
    await first("A document unique to the first turn.");
    await page.locator(".attach-chip").waitFor();
    await send.click();
    await reply("Read the first draft");
    await input.fill("Unrelated second question");
    await input.press("Enter");
    await reply("Unrelated second question");
    assert.deepEqual(chats, [
      { text: "Read the first draft", attached: ["A document unique to the first turn."] },
      { text: "Unrelated second question", attached: [] },
    ]);

    const cancelled = await beginRead("cancelled.pdf");
    await input.fill("Send without the cancelled file");
    assert(await page.getByRole("button", { name: "Retry", exact: true }).first().isDisabled());
    assert(await page.getByRole("button", { name: "Which paper should I read first?" }).isDisabled());
    await cancel.click();
    await send.click();
    await reply("Send without the cancelled file");
    await cancelled("Late cancelled content.");
    assert.deepEqual(chats.at(-1).attached, []);

    const superseded = await beginRead("previous-chat.pdf");
    await page.getByRole("button", { name: /^Saved discussion/ }).click();
    await page.getByText("Saved question", { exact: true }).waitFor();
    await input.fill("After switching chats");
    const failed = await beginRead("failed.pdf");
    await superseded("Content from a different chat.");
    assert(await send.isDisabled());
    await failed("", 503);
    await page.getByText(/Could not read 1 file/).waitFor();
    assert.equal(await input.inputValue(), "After switching chats");
    await send.click();
    await reply("After switching chats");
    assert.deepEqual(chats.at(-1).attached, []);
    assert.equal(await page.locator(".attach-chip").count(), 0);

    await input.fill("Plan a search");
    const planFile = await beginRead("plan.pdf");
    await planFile("Context for the proposed plan.");
    await send.click();
    const confirm = page.getByRole("button", { name: "Search", exact: true });
    await confirm.waitFor();
    assert.deepEqual(chats.at(-1).attached, ["Context for the proposed plan."]);
    assert.equal(await page.locator(".attach-chip").count(), 0);
    const planRead = await beginRead("pending-plan.pdf");
    assert(await confirm.isDisabled());
    await cancel.click();
    await planRead("Cancelled plan file.");
    const revision = await beginRead("revision.pdf");
    await revision("Evidence for the revised search.");
    await confirm.click();
    await reply("Search this plan using the attached context.");
    assert.deepEqual(chats.at(-1).attached, ["Evidence for the revised search."]);
    await input.fill("Plan a search again");
    await input.press("Enter");
    await confirm.click();
    const next = await beginRead("follow-up.pdf");
    await input.fill("Queued follow-up");
    const queue = page.getByRole("button", { name: "Queue follow-up" });
    assert(await queue.isDisabled());
    await input.press("Enter");
    assert.equal(await input.inputValue(), "Queued follow-up");
    await next("Context for the queued follow-up.");
    await queue.click();
    assert(await upload.isDisabled());
    searchRelease.resolve();
    await reply("Queued follow-up");
    assert.equal(searches.length, 1);
    assert.deepEqual(chats.at(-1), { text: "Queued follow-up", attached: ["Context for the queued follow-up."] });
    assert.deepEqual(errors, []);
    console.log("PASS attachment gating, keyboard and alternate sends, cancellation, failure, history isolation, one-time context and queued follow-up");
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
