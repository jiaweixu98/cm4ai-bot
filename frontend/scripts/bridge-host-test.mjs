import assert from 'node:assert/strict';
import { inBridgeIframe, isBridgeOrigin, postToBridge } from '../app/lib/bridgeHost.js';

const graph = 'https://graph.example';
const chat = 'https://chat.example';
const sent = [];
function frame(child, host, referrer) {
  const parent = {
    get location() {
      if (host !== child) throw Error('Cross-origin window');
      return new URL(host);
    },
    postMessage: (message, origin) => sent.push([message, origin]),
  };
  globalThis.window = { location: new URL(child), parent };
  globalThis.document = { referrer };
}
assert.equal(inBridgeIframe(), false);
frame(graph, graph, '');
assert(isBridgeOrigin(graph));
postToBridge('ready');
assert.deepEqual(sent.pop(), ['ready', graph]);
process.env.NEXT_PUBLIC_GRAPH_ORIGINS = graph;
frame(chat, graph, graph + '/');
assert(isBridgeOrigin(graph));
postToBridge('back');
assert.deepEqual(sent.pop(), ['back', graph]);
delete process.env.NEXT_PUBLIC_GRAPH_ORIGINS;
assert.equal(isBridgeOrigin(graph), false);
postToBridge('ready');
assert.deepEqual(sent, []);
frame('http://localhost:3100', 'http://localhost:4173', 'http://localhost:4173/');
assert(isBridgeOrigin('http://localhost:4173'));
window.parent = window;
assert.equal(inBridgeIframe(), false);
assert.equal(isBridgeOrigin(window.location.origin), false);
console.log('PASS exact parent target for same-origin, configured cross-origin and local graph; standalone and undeclared origin stay disconnected');
