"""Curated Graph profiles stay useful before entering the snapshot indexes."""
import ast
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from bridge_metadata import BridgeMetadataClient, BridgeMetadataUnavailable
from catalog_context import ContextLibrary, is_author_id, is_catalog_author
from context_models import ContextChoices, PublicationFilter, SelectedPublication
from context_selection import resolve_references, revalidate_session
from research_tools import ResearchTools, library_paper

CATALOG = {'id':-1,'fullName':'Curated Researcher','primaryAffiliation':'Reviewed Institute',
    'affiliations':[{'institution':'Reviewed Institute','trusted':True}],
    'orcid':'0000-0000-0000-0080','topics':['Retinal imaging'],'isBridge2AiPi':True,
    'papers':[{'id':101,'title':'Retinal imaging standards','year':2024,'doi':'10.0000/retina'},
              {'id':102,'title':'Speech methods','year':2025,'url':'https://example.org/speech'}]}
SOURCE = ast.parse(Path(__file__).with_name('main.py').read_text())


def actual_main(library, snapshot=None):
    names={'_get_author_details','_build_catalog_author_details','author_publications',
           'resolve_context_publications','ResolvePublicationsRequest'}
    ns=dict(app=FastAPI(),HTTPException=HTTPException,asyncio=asyncio,
            BaseModel=BaseModel,Field=Field,SelectedPublication=SelectedPublication,
            PublicationFilter=PublicationFilter,is_author_id=is_author_id,is_catalog_author=is_catalog_author,
            _context_library=lambda:library,load_paper_library=lambda:snapshot,
            load_author_nodes=lambda:{'1':{'features':{'FullName':'Indexed Researcher'}}},
            _get_catalog_author=library.catalog)
    exec(compile(ast.Module(body=[n for n in SOURCE.body if getattr(n,'name','') in names],type_ignores=[]),
                 '<production catalog routes>','exec'),ns)
    return ns


class CatalogContextTests(unittest.TestCase):
    def setUp(self):
        # Existing indexed author fixture exercises real correction-aware SQLite.
        from test_paper_discovery import DiscoveryTests
        self.fixture=DiscoveryTests();self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.record=deepcopy(CATALOG)
        self.lookup=Mock(side_effect=lambda aid:deepcopy(self.record) if aid=='-1' else None)
        self.library=ContextLibrary(self.fixture.library,self.lookup)
        self.main=actual_main(self.library,self.fixture.library)

    def service(self):
        return ResearchTools(lambda *_:[], self.main['_get_author_details'],lambda *_:[],
                             path=Mock(),similar=Mock(),library=self.library,self_id='-1')

    def test_unlinked_and_curated_catalogs_do_not_assume_shared_authorship(self):
        service = self.service()
        for viewer, focal in [('unlinked', '1'), ('-1', '1'), ('1', '-1'), ('1', '1')]:
            service.self_id = viewer
            plain = service.list_author_publications(focal)
            self.assertEqual(plain['status'], 'ok')
            self.assertFalse(plain['authorship_comparison_available'])
            self.assertTrue(all('catalog_authorship' not in p for p in plain['papers']))
            self.assertEqual(service.list_author_publications(focal, authorship='without_me')['status'],
                             'comparison_unavailable')

    def test_curated_identity_papers_and_picker_keep_graph_fields(self):
        details=self.main['_get_author_details']('-1')
        self.assertEqual(details['affiliation'],'Reviewed Institute')
        self.assertEqual(details['orcid'],CATALOG['orcid'])
        self.assertEqual(details['topics'],['Retinal imaging'])
        self.assertTrue(details['is_bridge2ai_member'])
        self.assertEqual(details['papers'][0]['work_id'],'catalog:-1:101')
        self.assertIsNone(details['papers'][0]['OpenAlexWork'])
        page=asyncio.run(self.main['author_publications']('-1',q='speech',limit=1))
        self.assertEqual(page['total'],1)
        self.assertEqual(page['papers'][0]['work_id'],'catalog:-1:102')
        self.assertEqual(page['publication_mode'],'curated_catalog')
        self.lookup.assert_called_once_with('-1')

    def test_positive_indexed_author_policy_and_alias_are_unchanged(self):
        self.assertEqual(self.library.publication_page('1'),self.fixture.library.publication_page('1'))
        refs=[{'author_id':'1','work_id':'W1001'}]
        self.assertEqual(self.library.selected_publications(refs),self.fixture.library.selected_publications(refs))
        self.assertEqual(self.main['_get_author_details']('1')['name'],'Indexed Researcher')
        self.lookup.assert_not_called()

    def test_selected_and_explicit_empty_context_remain_scoped(self):
        selected={'author_id':'-1','work_id':'catalog:-1:102'}
        choices=ContextChoices(selected_publications=[selected],publication_scope='selected',
                               publication_filters=[{'author_id':'-1','affiliation':'all'}])
        refs=resolve_references(self.library,[p.model_dump() for p in choices.selected_publications])
        service=self.service();service.publication_scope='selected';service.selected_publication_refs=refs
        person=service.read_person_evidence('-1','speech')['person']
        self.assertEqual([p['work_id'] for p in person['papers']],['catalog:-1:102'])
        self.assertEqual(person['papers'][0]['url'],'https://example.org/speech')
        service.selected_publication_refs=[]
        self.assertEqual(service.read_person_evidence('-1','retinal')['person']['papers'],[])

    def test_stale_removed_or_foreign_papers_cannot_broaden_saved_selection(self):
        session={'aid':'-1','state':{'contextChoices':{'publicationScope':'selected',
            'selectedPapers':[{'author_id':'-1','work_id':'catalog:-1:101'},
                              {'author_id':'-1','work_id':'W1001'},
                              {'author_id':'1','work_id':'W1001'}]}}}
        choices=revalidate_session(session,self.library)['state']['contextChoices']
        self.assertEqual([p['work_id'] for p in choices['selectedPapers']],['catalog:-1:101'])
        self.record['papers']=self.record['papers'][1:]
        fresh=ContextLibrary(self.fixture.library,self.lookup)
        restored=revalidate_session(session,fresh)['state']['contextChoices']
        self.assertEqual(restored['publicationScope'],'selected')
        self.assertEqual(restored['selectedPapers'],[])
        session['state']['contextChoices']['publicationFilters']=[{'author_id':'-1','affiliation':'stale-group'}]
        self.assertEqual(revalidate_session(session,fresh)['state']['contextChoices']['selectedPapers'],[])

    def test_legacy_title_selection_and_missing_profiles_are_safe(self):
        self.assertEqual(resolve_references(self.library,[],['Speech methods'],'-1')[0]['work_id'],'catalog:-1:102')
        self.assertEqual(self.service().read_person_evidence('-2','')['status'],'not_found')
        self.assertEqual(resolve_references(self.library,[{'author_id':'-2','work_id':'catalog:-1:101'}]),[])
        with self.assertRaises(HTTPException) as error:
            asyncio.run(self.main['author_publications']('-1',affiliation='not-a-real-group'))
        self.assertEqual(error.exception.status_code,400)

    def test_graph_outage_propagates_without_false_empty_context(self):
        self.lookup.side_effect=BridgeMetadataUnavailable('unavailable')
        with self.assertRaises(BridgeMetadataUnavailable):self.library.selected_publications([{'author_id':'-1','work_id':'catalog:-1:101'}])
        with self.assertRaises(BridgeMetadataUnavailable):self.main['_get_author_details']('-1')

    def test_index_only_features_report_not_indexed_without_querying_indexes(self):
        service=self.service()
        for result in [service.find_similar_work('-1'),service.explore_coauthors('-1','','','',None,None),
                       service.get_connection('-1','1')]:
            self.assertEqual(result['status'],'unavailable')
            self.assertEqual(result['reason'],'not_indexed')
        service.path.assert_not_called();service.similar.assert_not_called()
        self.assertFalse(any(e.get('source')=='coauthor_graph' for e in service.evidence.values()))

    def test_indexed_coauthor_discovery_preserves_shared_cache_byte_accounting(self):
        service=self.service()
        result=service.explore_coauthors('1','','','',None,None)
        self.assertEqual(result['status'],'ok')
        snapshot=self.fixture.library
        self.assertTrue(snapshot._explore_cache)
        self.assertGreater(snapshot._explore_bytes,0)
        self.assertEqual(snapshot._explore_bytes,sum(snapshot._explore_sizes.values()))
        self.assertNotIn('_explore_bytes',self.library.__dict__)

    def test_current_curated_profile_resolves_by_exact_name_without_index_membership(self):
        service=self.service()
        service._person('-1',limit=0)
        result=service.resolve_person('Curated Researcher')
        self.assertEqual(result['status'],'resolved')
        self.assertEqual(result['people'][0]['author_id'],'-1')

    def test_missing_snapshot_never_crashes_or_silently_broadens_indexed_context(self):
        library=ContextLibrary(None,self.lookup)
        with self.assertRaises(BridgeMetadataUnavailable):library.publication_page('1')
        with self.assertRaises(BridgeMetadataUnavailable):library.publication_condition('1')
        self.assertEqual(len(library.publication_page('-1')['papers']),2)

    def test_curated_paper_evidence_never_manufactures_openalex_identifiers(self):
        service=self.service();paper=self.library.work('catalog:-1:101')
        record=service._library_record(paper)
        self.assertEqual(record['work_id'],'catalog:-1:101')
        self.assertEqual(record['url'],'https://doi.org/10.0000/retina')
        self.assertNotIn('openalex_id',record)

    def test_merged_catalog_alias_uses_canonical_identity_and_discards_stale_selection(self):
        self.record['id']=-9
        self.assertEqual(self.library.canonical_author('-1'),'-9')
        self.assertEqual(self.library.publication_page('-1')['author_id'],'-9')
        self.assertEqual(self.library.author_works('-1')[0]['work_id'],'catalog:-9:101')
        current={'author_id':'-9','work_id':'catalog:-9:101'}
        self.assertEqual(resolve_references(self.library,[current])[0]['author_id'],'-9')
        restored=revalidate_session({'aid':'-1','state':{'contextChoices':{
            'publicationScope':'selected','selectedPapers':[{'author_id':'-1','work_id':'catalog:-1:101'}]}}},self.library)
        self.assertEqual(restored['state']['contextChoices']['publicationScope'],'selected')
        self.assertEqual(restored['state']['contextChoices']['selectedPapers'],[])
        self.lookup.assert_called_once_with('-1')

    def test_context_operation_refreshes_mutations_after_cached_profile_read(self):
        client=BridgeMetadataClient('http://graph.local/api/catalog','')
        client.authors.put('-1',{'fullName':'Old','papers':[]})
        with patch.object(client,'_read',return_value=deepcopy(CATALOG)) as read:
            library=ContextLibrary(self.fixture.library,lambda aid:client.author(aid,fresh=True))
            self.assertEqual(len(library.author_works('-1')),2)
            self.assertEqual(len(library.author_works('-1')),2)
            read.assert_called_once()


class CatalogAgentInputTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_stream_keeps_old_new_and_unlinked_contexts(self):
        from research_agent import stream_research_turn, _fallback_answer
        from test_agent_recovery import request
        fixture=CatalogContextTests();fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for aid,scope,selected,count in [('1','eligible',[],2),('-1','eligible',[],2),
                ('-1','selected',[{'author_id':'-1','work_id':'catalog:-1:102'}],1),
                ('-1','selected',[],0),('unlinked','eligible',[],0)]:
            with self.subTest(aid=aid,scope=scope,selected=selected):
                service=fixture.service();service.self_id=''
                req=request();req.aid=aid
                req.context_choices=ContextChoices(publication_scope=scope,selected_publications=selected)
                captured=[]
                def run(*args,**kwargs):
                    captured.append(json.loads(args[1][-1]['content']))
                    async def events():
                        if False:yield None
                    return SimpleNamespace(final_output=_fallback_answer('Fixture response'),is_complete=True,stream_events=events)
                with patch('research_agent.AsyncOpenAI',return_value=AsyncMock()),patch('research_agent.Runner.run_streamed',side_effect=run):
                    [e async for e in stream_research_turn(req,service,'fixture-model')]
                current=captured[0]
                self.assertEqual(current['publication_scope'],scope)
                self.assertEqual(len(current.get('signed_in_researcher',{}).get('papers',[])),count)
                self.assertEqual(current['selected_publication_count'],len(selected))
                if aid=='-1':self.assertEqual(current['signed_in_researcher']['affiliation'],'Reviewed Institute')


if __name__=='__main__':unittest.main()
