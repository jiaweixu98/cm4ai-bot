"""Read-only integration check against an isolated Graph catalog fixture.

Usage: python catalog_context_smoke.py http://127.0.0.1:4173 -1
Uses actual publication/detail handlers and agent setup; model output is mocked.
"""
import asyncio
import json
import sys
from types import SimpleNamespace
from urllib.parse import urlparse
from unittest.mock import AsyncMock, patch
from bridge_metadata import BridgeMetadataClient
from catalog_context import ContextLibrary
from context_models import ContextChoices
from context_selection import revalidate_session
from research_agent import _fallback_answer, stream_research_turn
from research_tools import ResearchTools
from test_catalog_context import actual_main

async def run(base, aid):
    if urlparse(base).hostname not in {'localhost','127.0.0.1','::1'} or not aid.startswith('-'):
        raise SystemExit('Use a loopback Graph URL and disposable negative author ID')
    metadata=BridgeMetadataClient(base.rstrip('/')+'/api/catalog','')
    library=ContextLibrary(None,lambda key:metadata.author(key,fresh=True))
    handlers=actual_main(library)
    page=await handlers['author_publications'](aid)
    assert len(page['papers'])>=2,'Fixture must have at least two curated papers'
    details=handlers['_get_author_details'](aid)
    ref={'author_id':aid,'work_id':page['papers'][0]['work_id']}
    resolve=handlers['ResolvePublicationsRequest'](author_id=aid,references=[ref])
    selected=(await handlers['resolve_context_publications'](resolve))['selected_publications']
    assert selected[0]['title']==page['papers'][0]['title']
    choices=revalidate_session({'aid':aid,'state':{'contextChoices':{
        'publicationScope':'selected','selectedPapers':selected}}},library)['state']['contextChoices']
    assert choices['selectedPapers']==selected
    service=ResearchTools(lambda *_:[],handlers['_get_author_details'],lambda *_:[],library=library)
    req=SimpleNamespace(aid=aid,context_choices=ContextChoices(publication_scope='selected',selected_publications=[ref]),
        context_person_ids=[],search_results=[],conversation_history=[],user_input='Summarize my selected publication topic',
        current_query='',attached_context=[],working_context=SimpleNamespace(goal='',requirements=[]))
    inputs=[]
    def run_model(*args,**kwargs):
        inputs.append(json.loads(args[1][-1]['content']))
        async def events():
            if False:yield None
        return SimpleNamespace(final_output=_fallback_answer('Fixture response'),is_complete=True,stream_events=events)
    with patch('research_agent.AsyncOpenAI',return_value=AsyncMock()),patch('research_agent.Runner.run_streamed',side_effect=run_model):
        [item async for item in stream_research_turn(req,service,'fixture-model')]
    current=inputs[0]
    assert current['signed_in_researcher']['name']==details['name']
    assert current['signed_in_researcher']['affiliation']==details['affiliation']
    assert current['signed_in_researcher']['papers'][0]['work_id']==ref['work_id']
    assert current['selected_publication_count']==1
    print(json.dumps({'status':'passed','graph_author_id':aid,'curated_papers':page['total'],
        'selected_publications':1,'checks':['actual details handler','actual picker handler','resolve','session restore','mocked agent input'],
        'model_calls':0,'production_writes':0}))

if __name__=='__main__':asyncio.run(run(sys.argv[1],sys.argv[2]))
