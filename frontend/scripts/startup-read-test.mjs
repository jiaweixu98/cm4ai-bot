import assert from 'node:assert/strict';
import test from 'node:test';
import {httpReadError, retryStartupRead} from '../app/lib/startupRead.mjs';

test('closing chat cancels its pending retry without making another request', async () => {
  const controller = new AbortController();
  let attempts = 0;
  const retrying = Promise.withResolvers();
  const result = retryStartupRead(async () => {
    attempts++;
    throw httpReadError('Proxy unavailable', 502);
  }, controller.signal, () => retrying.resolve());
  await retrying.promise;
  controller.abort();
  await assert.rejects(result, {name: 'AbortError'});
  assert.equal(attempts, 1);
});

test('a permanent error or malformed response is reported without a retry', async () => {
  for (const error of [httpReadError('Expired identity', 401), new SyntaxError('Invalid JSON')]) {
    const controller = new AbortController();
    await assert.rejects(retryStartupRead(async () => { throw error; }, controller.signal,
      () => assert.fail('A permanent failure scheduled another request')), error);
  }
});
