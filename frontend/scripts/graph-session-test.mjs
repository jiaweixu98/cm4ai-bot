import assert from 'node:assert/strict';
import {bootstrapGraphSession} from '../app/lib/graphSession.mjs';
function fixture(responses){const calls=[];return {calls,fetchImpl:async(path,options)=>{calls.push(path);assert.equal(options.cache,'no-store');assert.equal(options.credentials,'same-origin');options.signal?.throwIfAborted();const [status,body]=responses[path]||[500,{}];return {status,ok:status>=200&&status<300,json:async()=>body};}};}
const auth='/api/matrix/session-auth',account='/api/account',mapping='/api/node-mapping';
let f=fixture({[auth]:[401,{}]});assert.deepEqual(await bootstrapGraphSession(f),{token:'',name:'',authorId:null});assert.deepEqual(f.calls,[auth]);
for(const id of ['5101834496',-12,null]){
 f=fixture({[auth]:[200,{token:'fresh-token'}],[account]:[200,{account:{identities:[{provider:'orcid',name:'Test researcher'}]}}],[mapping]:[200,{authorId:id}]});
 assert.deepEqual(await bootstrapGraphSession(f),{token:'fresh-token',name:'Test researcher',authorId:id===null?null:String(id)});
}
f=fixture({[auth]:[200,{token:'google-token'}],[account]:[200,{account:{identities:[{provider:'google',name:'Google researcher'}]}}]});
assert.deepEqual(await bootstrapGraphSession(f),{token:'google-token',name:'Google researcher',authorId:null});assert(!f.calls.includes(mapping));
for(const path of [auth,account,mapping]){
 f=fixture({[auth]:[200,{token:'fresh'}],[account]:[200,{account:{identities:[{provider:'orcid',name:'Test'}]}}],[mapping]:[200,{authorId:1}],[path]:[503,{}]});
 await assert.rejects(()=>bootstrapGraphSession(f));
}
await assert.rejects(()=>bootstrapGraphSession({fetchImpl:async()=>{throw new TypeError('network');}}));
const controller=new AbortController();controller.abort();f=fixture({[auth]:[200,{token:'unused'}]});await assert.rejects(()=>bootstrapGraphSession({...f,signal:controller.signal}),{name:'AbortError'});
f=fixture({[auth]:[200,{}]});await assert.rejects(()=>bootstrapGraphSession(f));
console.log('PASS graph cookie identity for ORCID, Google-only, catalog-only, unlinked and guest accounts, plus invalid data, upstream errors and cancellation');
