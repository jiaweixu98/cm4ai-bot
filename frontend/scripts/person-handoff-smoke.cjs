// Exercise the public Graph handoff URL, startup retry and outgoing Chat context.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const base = process.env.CHAT_SMOKE_BASE || 'http://127.0.0.1:3100';
const person = {author_id: '5089373684', name: 'Handoff Researcher', affiliation: 'Example Institute'};
const saved = {id: 'saved', title: 'Earlier conversation', intent: 'collaborator', revision: 1,
  focal_author_id: 'unlinked', messages: [{role: 'user', content: 'Earlier question'}], state: {intent: 'collaborator'}};

async function run(browser, {signedIn = false, handoff = true, fresh = true, failure = null, planIntent = null}) {
  const context = await browser.newContext();
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    if (signedIn) await page.addInitScript(() => sessionStorage.setItem('matrix_user_token','test-user'));
    let fail = failure, detailReads = 0, submitted, searchBody;
    const mentor = planIntent === 'mentor';
    const study = mentor ? 'Learn federated clinical analysis' : 'Validate a clinical model';
    const plan = {schema_version:'research-fit-v1',question:study, intent:planIntent,
      fields:{topic:['clinical data'], method:['federated analysis'],population:[],setting:['clinical sites'],
        evidence_stage:mentor ? [] : ['validation'],needed_capability:[study],constraints:[]},
      context:{team_author_ids:mentor ? [] : [person.author_id],selected_work_ids:[],exclude_recorded_direct_coauthors:!mentor},
      scope:mentor ? 'bridge2ai' : 'all',affiliation_filters:[],retrieval_query:study,status:'ready',
      clarification_question:null,clarification_options:[]};
    await context.route('**/api/**', async route => {
      const req = route.request(), path = new URL(req.url()).pathname;
      let json = {topics: [], people: []};
      if (path === '/api/author/' + person.author_id) {
        if (fail === 'person') return route.fulfill({status:503,json:{}});
        if (fail === 'missing') return route.fulfill({status:404,json:{}});
        json = person;
      } else if (path === '/api/chat-sessions' && req.method() === 'GET') {
        if (fail === 'history') return route.fulfill({status:503,json:{}});
        json = {sessions:[saved]};
      } else if (path === '/api/chat-sessions/saved' && req.method() === 'GET') {
        detailReads++;
        json = {session:saved};
      } else if (path.startsWith('/api/chat-sessions') && ['POST','PUT'].includes(req.method())) {
        json = {session:{...req.postDataJSON(),id:'fresh-chat',revision:1}};
      } else if (path === '/api/chat-lite') {
        submitted = req.postDataJSON();
        json = planIntent ? {action:'search',query:study,research_plan:plan}
                          : {action:'agent',result_update:'keep',reply:'Received the test message.'};
      } else if (path === '/api/search-people') {
        searchBody = req.postDataJSON();
        json = {candidates:[]};
      }
      await route.fulfill({json});
    });
    const params = new URLSearchParams({embedded:'1',aid:'unlinked',intent:'collaborator'});
    if (fresh) params.set('fresh','1');
    if (handoff) { params.set('handoff','person'); params.set('context_person_id',person.author_id); }
    await page.goto(base + '/?' + params);
    if (failure === 'person' || failure === 'history') {
      const retry = page.getByRole('button',{name:'Retry loading'});
      await retry.waitFor();
      assert.equal(new URL(page.url()).searchParams.has('context_person_id'),false);
      fail = null;
      await retry.click(); // Replays startup after the handoff parameters have been removed.
    }
    const composer = page.getByLabel('Describe the research help you need');
    await composer.waitFor();
    assert.equal(await composer.inputValue(),'');
    const selected = page.getByRole('button',{name:'Remove Handoff Researcher from this chat'});
    if (handoff && failure !== 'missing') await selected.waitFor();
    else assert.equal(await selected.count(),0);
    if (failure === 'missing') await page.getByText(/selected researcher could not be loaded/).waitFor();
    if (signedIn && !handoff && !fresh) await page.getByText('Earlier question',{exact:true}).waitFor();
    assert.equal(detailReads, signedIn && !handoff && !fresh ? 1 : 0);
    assert.equal(new URL(page.url()).searchParams.has('context_person_id'),false);
    const question = planIntent ? (mentor ? 'Find a mentor for federated clinical analysis.' : 'Find a collaborator for clinical model validation.')
                                : 'Discuss the people selected in this conversation.';
    await composer.fill(question);
    await page.getByRole('button',{name:'Send message',exact:true}).click();
    if (planIntent) {
      await page.getByRole('button',{name:'Search',exact:true}).click();
      await page.getByText('No researchers found for that topic.',{exact:true}).waitFor();
      assert.deepEqual(searchBody.research_plan,plan);
      assert.equal(searchBody.bridge2ai_only,mentor);
      assert.equal(searchBody.outside_network,!mentor);
      assert.deepEqual(searchBody.team_member_ids,mentor ? [] : [person.author_id]);
      assert.equal(Object.hasOwn(searchBody,'representative_titles'),false);
    } else {
      await page.getByText('Received the test message.',{exact:true}).waitFor();
    }
    assert.deepEqual(submitted.context_person_ids, handoff && failure !== 'missing' ? [person.author_id] : []);
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch({channel:process.env.CHAT_SMOKE_CHANNEL || 'chrome'});
  try {
    for (const options of [{},{signedIn:true},{signedIn:true,failure:'history'},{failure:'person'},
                           {failure:'missing'},{signedIn:true,handoff:false},{signedIn:true,handoff:false,fresh:false},
                           {signedIn:true,planIntent:'mentor'},{signedIn:true,planIntent:'collaborator'}]) {
      await run(browser, options);
    }
    console.log('PASS guest/signed-in person handoff, startup replay after history/person outages, 404, fresh entry, ordinary restore, outgoing context and explicit mentor/team search plan payloads.');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
