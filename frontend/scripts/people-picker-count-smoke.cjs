const assert = require('node:assert/strict');
const {chromium} = require('playwright');

const base = process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';
const people = Array.from({length: 7}, (_, index) => ({
  authorId: 100 + index, name: `Researcher ${index + 1}`,
}));

(async () => {
  const browser = await chromium.launch({channel: process.env.CHAT_SMOKE_CHANNEL || 'chrome'});
  try {
    for (const width of [390, 1280]) {
      const context = await browser.newContext({viewport: {width, height: 844}});
      const page = await context.newPage();
      let savedCount = 5;
      await page.route('**/api/**', route => {
        const path = new URL(route.request().url()).pathname;
        const json = path === '/api/saved-people' ? {people: people.slice(0, savedCount)} : {};
        return route.fulfill({json});
      });

      const toggle = page.getByRole('button', {name: 'Add people to this chat', exact: true});
      const picker = page.getByRole('dialog', {name: 'Add people to this chat'});
      for (savedCount of [5, 6, 7]) {
        await page.goto(base + '/?fresh=1&aid=unlinked');
        await toggle.getByText('Add people', {exact: true}).waitFor();
        await toggle.click();
        const options = picker.locator('.people-picker-option');
        await options.nth(4).waitFor();
        const overflow = picker.locator('.people-picker-more');
        if (savedCount === 5) {
          assert.equal(await overflow.count(), 0);
        } else {
          const expected = savedCount === 6 ? '1 more saved person' : '2 more saved people';
          assert.equal(await overflow.innerText(), expected + '. Search by name to find one.');
        }
        await options.nth(0).getByRole('button', {name: 'Add', exact: true}).click();
        await toggle.getByText('1 person', {exact: true}).waitFor();
        await toggle.click();
        await options.nth(1).getByRole('button', {name: 'Add', exact: true}).click();
        await toggle.getByText('2 people', {exact: true}).waitFor();
        for (const name of ['Researcher 1', 'Researcher 2']) {
          await page.getByRole('button', {name: `Remove ${name} from this chat`}).click();
        }
        await toggle.getByText('Add people', {exact: true}).waitFor();
      }
      console.log(`PASS ${width}px: 0/1/2 selected people and 0/1/2 additional saved people`);
      await context.close();
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
