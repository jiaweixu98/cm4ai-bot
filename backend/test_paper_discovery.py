import json
import os
import sqlite3
import tempfile
import unittest
import unicodedata
from pathlib import Path
from unittest.mock import patch
from paper_library import PaperLibrary, title_key
from paper_discovery import audience, explore as source_explore, explore_people

def current_affiliations(aid):
    return [{"institution":"Clinical Institute","ror_id":"https://ror.org/012345678","source":"orcid","trusted":True,"is_current":True}] if str(aid)=="2" else []

def explore(*args, **kwargs):
    return source_explore(*args, affiliation_lookup=current_affiliations, **kwargs)

from geography import Geography


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        db = sqlite3.connect(self.path / 'papers.sqlite')
        db.executescript('''CREATE TABLE papers(work_id TEXT PRIMARY KEY,title TEXT,abstract TEXT,year INTEGER,venue TEXT,doi TEXT,doi_key TEXT,pmid TEXT,cited_by INTEGER,primary_topic TEXT,primary_field TEXT,title_key TEXT);
            CREATE TABLE paper_authors(work_id TEXT,author_id INTEGER,position INTEGER,affiliation_status TEXT);
            CREATE TABLE publication_groups(author_id INTEGER,group_id TEXT,institution TEXT,ror_id TEXT,status TEXT);
            CREATE TABLE publication_affiliations(author_id INTEGER,work_id TEXT,group_id TEXT);
            INSERT INTO papers VALUES('W1001','Clinical phenotyping with health records','clinical phenotyping electronic records',2025,NULL,NULL,NULL,NULL,0,NULL,NULL,'clinical phenotyping with health records'),
                ('W1002','Portable clinical phenotyping systems','clinical phenotyping electronic records',2024,NULL,NULL,NULL,NULL,0,NULL,NULL,'portable clinical phenotyping systems'),
                ('W1003','Ocean ecosystem biology','coral ocean ecosystems',2020,NULL,NULL,NULL,NULL,0,NULL,NULL,'ocean ecosystem biology');
            UPDATE papers SET primary_topic='clinical phenotyping' WHERE work_id IN ('W1001','W1002');
            UPDATE papers SET primary_topic='ocean' WHERE work_id='W1003';
            INSERT INTO paper_authors VALUES('W1001',1,1,'confirmed'),('W1001',2,2,'unrecognised'),('W1002',3,1,'unknown'),('W1003',1,1,'confirmed'),('W1003',4,2,'unknown');
            INSERT INTO publication_groups VALUES(2,'institution','Clinical Institute','https://ror.org/012345678','unrecognised');
            INSERT INTO publication_affiliations VALUES(2,'W1001','institution');
            CREATE VIRTUAL TABLE papers_fts USING fts5(title,abstract,content='papers',content_rowid='rowid');
            INSERT INTO papers_fts(papers_fts) VALUES('rebuild');''')
        db.commit(); db.close()
        (self.path / 'snapshot_manifest.json').write_text(json.dumps({'snapshot_version':'test-v1'}))
        self.state = self.path / 'decisions.sqlite'
        with sqlite3.connect(self.state) as state:
            state.executescript('''CREATE TABLE excluded_links(snapshot_version TEXT,author_id INTEGER,work_id TEXT);
                CREATE TABLE decisions(author_id INTEGER,group_id TEXT,rejected INTEGER); CREATE TABLE decision_events(revision INTEGER PRIMARY KEY);''')
        self.env = patch.dict(os.environ, {'PROFILE_DECISIONS_DB':str(self.state)})
        self.env.start()
        self.library = PaperLibrary.open(str(self.path))

    def tearDown(self):
        self.env.stop(); self.directory.cleanup()

    def test_audience_excludes_source_authors_and_has_real_support(self):
        result = audience(self.library,None,'W1001')
        self.assertEqual([r['author_id'] for r in result['people']],['3'])
        self.assertEqual(result['people'][0]['matched_papers'][0]['work_id'],'W1002')
        self.assertEqual(result,audience(self.library,None,'W1001'))
        self.assertEqual(audience(self.library,None)['status'],'needs_paper')

    def test_catalog_filters_use_printed_labels_and_legacy_rejections(self):
        (self.path / 'author_metadata.json').write_text(json.dumps([{'id':2,'affiliations':[
            {'institution':'Clinical Institute, imported alias','ror_id':'https://ror.org/012345678','source':'publication'}]}]))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO publication_groups VALUES(2,'orphan','No assigned papers','','unrecognised')")
        self.assertEqual(self.library.publication_condition('2')[2]['filter_options'],[
            {'group_id':'institution','institution':'Clinical Institute','ror_id':'https://ror.org/012345678'}])
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO decisions VALUES(2,'institution',1)")
        self.assertEqual(self.library.publication_condition('2')[2]['filter_options'],[])

    def test_primary_affiliation_prefers_current_trusted_then_latest(self):
        from tkg_publications import primary_affiliation
        rows = [
            {'institution':'Imported newest','is_current':True,'start_year':2026,'trusted':False},
            {'institution':'Historical trusted','source':'orcid','start_year':2010,'end_year':2020},
            {'institution':'Current trusted','source':'orcid','is_current':True,'start_year':2022},
        ]
        self.assertEqual(primary_affiliation(rows),'Current trusted')
        self.assertEqual(primary_affiliation(rows[:2]),'Historical trusted')
        self.assertEqual(primary_affiliation(rows[:1]),'Imported newest')
        self.assertEqual(primary_affiliation([]),'')

    def test_audience_accepts_description_without_inventing_title(self):
        result = audience(self.library,None,abstract='clinical phenotyping electronic health records')
        self.assertEqual(result['status'],'ok')
        self.assertTrue(result['people'])
        self.assertEqual(result['source_paper']['title'],'')

    def test_audience_diversifies_before_a_large_papers_author_list_fills_the_pool(self):
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.executemany("INSERT INTO paper_authors VALUES('W1001',?,2,'unknown')", [(aid,) for aid in range(10, 70)])
            db.execute("INSERT INTO papers SELECT 'W1004','Clinical phenotype network analysis',abstract,year,venue,doi,doi_key,pmid,cited_by,primary_topic,primary_field,'clinical phenotype network analysis' FROM papers WHERE work_id='W1002'")
            db.execute("INSERT INTO paper_authors VALUES('W1004',100,1,'unknown')")
            rows = dict(db.execute('SELECT work_id,rowid FROM papers'))
        scores = {rows[work]: score for work, score in [('W1001', 3), ('W1002', 2), ('W1004', 1)]}
        with patch.object(self.library, 'score_query', return_value=scores):
            result = audience(self.library, None, abstract='clinical phenotyping', limit=4)
            self.assertEqual([p['author_id'] for p in result['people']], ['1', '3', '100', '2'])
            self.assertEqual(len({p['matched_papers'][0]['work_id'] for p in result['people'][:3]}), 3)
            self.assertEqual(result, audience(self.library, None, abstract='clinical phenotyping', limit=4))
            excluded = audience(self.library, None, abstract='clinical phenotyping', exclude_ids=['1'], limit=3)
            self.assertEqual([p['author_id'] for p in excluded['people']], ['2', '3', '100'])

    def test_audience_duplicate_exports_do_not_count_as_distinct_publications(self):
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO papers SELECT 'W1004',upper(title),abstract,year,venue,doi,doi_key,pmid,cited_by,primary_topic,primary_field,title_key FROM papers WHERE work_id='W1001'")
            db.execute("INSERT INTO paper_authors VALUES('W1004',5,1,'unknown')")
            rows = dict(db.execute('SELECT work_id,rowid FROM papers'))
        scores = {rows[work]: score for work, score in [('W1001', 3), ('W1004', 2), ('W1002', 1)]}
        with patch.object(self.library, 'score_query', return_value=scores):
            result = audience(self.library, None, abstract='clinical phenotyping', limit=4)
        self.assertEqual([p['author_id'] for p in result['people']], ['1', '3', '2', '5'])
        self.assertEqual(result['people'][-1]['matched_papers'][0]['work_id'], 'W1004')
        self.assertTrue(all(self.library.owns(p['author_id'], paper['work_id'])
                            for p in result['people'] for paper in p['matched_papers']))

    def test_keyword_evidence_ranks_only_profile_eligible_publications(self):
        (self.path / 'author_metadata.json').write_text(json.dumps([
            {'id': 2, 'affiliations': current_affiliations('2')}
        ]))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1002',2,2,'unknown')")
            rowids = dict(db.execute('SELECT work_id,rowid FROM papers'))
        self.assertEqual(self.library.eligible_work_ids('2'), {'W1001'})
        scores = {rowids['W1002']: 10., rowids['W1001']: 1.}
        with patch.object(self.library, 'score_query', return_value=scores):
            matched = self.library.matched_papers('2', 'clinical phenotyping', limit=1)
            self.assertEqual([paper['work_id'] for paper in matched], ['W1001'])

    def test_audience_and_card_followups_use_the_same_eligible_publications(self):
        (self.path / 'author_metadata.json').write_text(json.dumps([{'id': 2, 'affiliations': [
            {'institution': 'Other Current Institution', 'source': 'orcid', 'is_current': True}]}]))
        result = audience(self.library, None, abstract='clinical phenotyping')
        self.assertNotIn('2', [person['author_id'] for person in result['people']])
        self.assertEqual(explore(self.library, '1', from_year=2021)['people'], [])
        self.assertTrue(all(paper['work_id'] in self.library.eligible_work_ids(person['author_id'])
                            for person in result['people'] for paper in person['matched_papers']))
        from research_tools import ResearchTools
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'}, lambda *_: [], library=self.library)
        supplied = [{'author_id': person['author_id'], 'papers': person['matched_papers']} for person in result['people']]
        context = tools.read_context('', [], [p['author_id'] for p in supplied], supplied)
        self.assertTrue(all(person['papers'] for person in context['displayed_people_in_order']))

    def test_my_coauthors_use_viewer_and_combine_shared_years_with_current_institution(self):
        from research_tools import ResearchTools
        from research_agent import render_answer
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}',
            'affiliations': current_affiliations(aid)}, lambda *_: [], library=self.library, self_id='1')
        tools.read_context('1', ['4'], [])
        result = tools.explore_coauthors('', '', 'Clinical Institute', '', 2021, 2026, limit=10)
        self.assertEqual(result['filters']['author_id'], '1')
        self.assertEqual([p['author_id'] for p in result['people']], ['2'])
        self.assertTrue(all(2021 <= int(paper['year']) <= 2026 for paper in result['people'][0]['papers']))
        rendered = render_answer(self._answer('Here are your coauthors.'), tools)
        self.assertEqual(rendered['suggested_followups'], [])
        answer = self._answer('Here are your coauthors.')
        answer.suggested_followups = ['Compare the shared publications of these coauthors']
        self.assertEqual(render_answer(answer, tools)['suggested_followups'], answer.suggested_followups)
        empty = tools.explore_coauthors('', '', 'Clinical Institute', '', 2000, 2020)
        self.assertEqual(empty['people'], [])

    def test_missing_audience_reason_is_concrete_and_primary_evidence_stays_first(self):
        from research_agent import render_answer, ShortlistEntry
        tools = self._tools()
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('', '', 'clinical phenotyping')
        person = tools.result_people[0]
        primary = person['matched_paper_evidence_id']
        # Give the person another owned paper; model citations can be reversed.
        secondary = tools._remember_paper(person['author_id'], {'Title': 'Other clinical methods', 'PubYear': 2024})
        entry = ShortlistEntry(author_id=person['author_id'], why='See supporting publication.',
                               evidence_ids=[secondary['evidence_id'], primary])
        rendered = render_answer(self._answer('Potential audience.', shortlist=[entry]), tools)
        card = rendered['shortlist'][0]
        self.assertEqual(card['papers'][0]['evidence_id'], primary)
        self.assertEqual(card['papers'][0]['work_id'], person['papers'][0]['work_id'])
        self.assertIn(card['papers'][0]['title'], card['why'])
        self.assertNotIn('See supporting publication', card['why'])

    def test_reason_repair_uses_only_owned_cited_papers_and_the_proposed_topic(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from research_agent import _repair_reasons, ShortlistEntry
        from research_tools import library_paper
        tools = self._tools()
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('', '', 'clinical phenotyping electronic records')
        person = tools.result_people[0]
        foreign = tools._remember_paper('3', library_paper(self.library.work('W1002')))
        entry = ShortlistEntry(author_id=person['author_id'], why='',
            evidence_ids=[person['papers'][0]['evidence_id'], foreign['evidence_id']])
        create = AsyncMock(return_value=SimpleNamespace(output_text=json.dumps({'reasons': ['Their clinical phenotyping paper addresses the proposed use of electronic records.']})))
        asyncio.run(_repair_reasons(SimpleNamespace(responses=SimpleNamespace(create=create)), 'test',
                                     self._answer('Audience.', shortlist=[entry]), tools))
        sent = json.loads(create.call_args.kwargs['input'])
        self.assertIn('clinical phenotyping electronic records', sent['request'])
        self.assertEqual([p['title'] for p in sent['researchers'][0]['papers']], [person['papers'][0]['title']])
        self.assertIn('electronic records', entry.why)

    def test_explore_dates_apply_to_joint_papers_and_geography_has_a_source(self):
        self.assertEqual(explore(self.library,1,from_year=2021)['people'][0]['author_id'],'2')
        self.assertEqual(explore(self.library,1,to_year=2021)['people'][0]['author_id'],'4')
        self.assertEqual(explore(self.library,1,specialty='clinical phenotyping')['people'][0]['author_id'],'2')
        places=Geography({'012345678':{'country_code':'US','country_name':'United States','subdivision_code':'CA',
            'subdivision_name':'California','city':'San Diego','continent_code':'NA','continent_name':'North America'}},live=None,version='fixture')
        for typed in ('US','U.S.','USA','united states','America','California','US-CA','san diego','North America','San Diego, CA'):
            result=explore(self.library,1,geography=typed,locations=places)
            self.assertEqual([p['author_id'] for p in result['people']],['2'],typed)
        result=explore(self.library,1,geography='US',locations=places)
        self.assertEqual(result['people'][0]['location_evidence'][0]['source'],'https://ror.org/012345678')
        self.assertEqual(result['geography_basis'],'current_trusted_affiliations')
        self.assertEqual(result['geography_locations_version'],'fixture')
        # Person 4 has no resolved current trusted institution.
        self.assertFalse(result['geography_complete']); self.assertEqual(result['geography_unresolved_people'],1)
        self.assertEqual(result['geography_checked_people'],1)
        for typed in ('UK','Germany','Texas','Europe','CA'):  # CA alone is Canada
            self.assertEqual(explore(self.library,1,geography=typed,locations=places)['people'],[],typed)

    def test_institution_filter_ignores_punctuation_and_accepts_initials(self):
        for wanted in ('clinical-institute','CLINICAL  INSTITUTE.'):
            self.assertEqual([p['author_id'] for p in explore(self.library,1,institution=wanted,from_year=2021)['people']],['2'],wanted)
        from paper_discovery import _institution_matches as same
        self.assertTrue(same('UCSF','University of California, San Francisco') and same('MIT','Massachusetts Institute of Technology'))
        self.assertFalse(same('ucsf','Stanford University') or same('UCSD','University of California, San Francisco'))
        self.assertEqual(explore(self.library,1,institution='Other Place',from_year=2021)['people'],[])

    def test_unknown_ror_uses_bounded_live_lookup_and_caches_failures(self):
        calls=[]
        def live(key):
            calls.append(key)
            raise OSError('offline')
        places=Geography({},live=live)
        for _ in range(2): explore(self.library,1,geography='US',locations=places)
        self.assertEqual(calls,['012345678'])  # the failure is cached
        result=explore(self.library,1,geography='US',locations=places)
        self.assertEqual(result['people'],[]); self.assertFalse(result['geography_complete'])

    def test_historical_and_imported_affiliations_cannot_establish_geography(self):
        places=Geography({'012345678':{'country_code':'US','country_name':'United States'}},live=None)
        for aff in ({'institution':'Clinical Institute','ror_id':'https://ror.org/012345678','trusted':True,'is_current':False,'end_year':2024},
                    {'institution':'Clinical Institute','ror_id':'https://ror.org/012345678','trusted':False,'is_current':True}):
            result=source_explore(self.library,1,geography='US',locations=places,affiliation_lookup=lambda aid:[aff])
            self.assertEqual(result['people'],[])

    def test_specialty_keeps_specific_terms_and_names_a_nearby_topic(self):
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO papers VALUES('W1005','Clinical glioblastoma radiation','clinical radiation resistance',2022,NULL,NULL,NULL,NULL,0,'glioblastoma',NULL,'clinical glioblastoma radiation')")
            db.execute("INSERT INTO paper_authors VALUES('W1005',1,1,'confirmed'),('W1005',5,2,'unknown')")
            rowid = db.execute("SELECT rowid FROM papers WHERE work_id='W1005'").fetchone()[0]
            db.execute("INSERT INTO papers_fts(rowid,title,abstract) VALUES(?,?,?)", (rowid, 'Clinical glioblastoma radiation', 'clinical radiation resistance'))
        result = explore(self.library, 1, specialty='clinical phenotyping')
        self.assertNotIn('5', [person['author_id'] for person in result['people']])
        matched = next(person for person in result['people'] if person['author_id'] == '2')
        self.assertTrue(all('phenotyp' in (paper['title'] + ' ' + (paper.get('abstract') or '')).casefold() for paper in matched['matched_papers']))
        empty = explore(self.library, 1, specialty='quantum cryptocurrency')
        self.assertEqual(empty['people'], [])
        self.assertIn('clinical phenotyping', empty['nearby_topics'])

    def test_topics_or_combined_categories_and_complete_pagination(self):
        first=explore_people(self.library,'1',topics=['clinical phenotyping','ocean'],coauthors_only=True,limit=1)
        second=explore_people(self.library,'1',topics=['clinical phenotyping','ocean'],coauthors_only=True,offset=1,limit=1)
        self.assertEqual(first['total'],2);self.assertTrue(first['has_more'])
        self.assertEqual([p['author_id'] for p in first['people']+second['people']],['2','4'])
        self.assertEqual(explore_people(self.library,'1',topics=['ocean'],from_year=2025,to_year=2025,coauthors_only=True)['people'],[])
        exact=explore_people(self.library,'1',topics=['clinical phenotyping'],from_year=2025,to_year=2025,coauthors_only=True)
        self.assertEqual([p['author_id'] for p in exact['people']],['2'])

    def test_all_topics_intersect_researchers_across_eligible_papers(self):
        topics=['clinical phenotyping','ocean']
        any_result=explore_people(self.library,topics=topics)
        self.assertEqual({p['author_id'] for p in any_result['people']},{'1','2','3','4'})
        both=explore_people(self.library,topics=topics,topic_match='all',limit=1)
        self.assertEqual([p['author_id'] for p in both['people']],['1'])
        self.assertEqual(both['total'],1)
        self.assertFalse(both['has_more'])
        self.assertEqual(explore_people(self.library,topics=topics,topic_match='all',offset=1)['people'],[])
        self.assertEqual(explore_people(self.library,topics=topics,topic_match='all',from_year=2024)['people'],[])
        self.assertEqual(explore_people(self.library,topics=['ocean','ocean'],topic_match='all')['total'],2)
        self.assertEqual(explore_people(self.library,topic_match='all')['total'],4)
        self.assertEqual(explore_people(self.library,topics=topics,topic_match='all',coauthors_only=True,author_id='1')['total'],0)
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO excluded_links VALUES('test-v1',1,'W1003')")
        self.assertEqual(explore_people(self.library,topics=topics,topic_match='all')['people'],[])

    def test_legacy_personal_notes_survive_without_becoming_active_context(self):
        from context_selection import revalidate_session
        personal={'interests':'Historical note','contacts':[{'name':'Prior connection'}],'useInterests':True}
        state=revalidate_session({'aid':'1','state':{'contextChoices':{'personalContext':personal}}},self.library)['state']
        self.assertEqual(state['contextChoices']['legacyPersonalContext'],personal)
        self.assertEqual(state['contextChoices']['personalContext']['interests'],'')
        self.assertEqual(state['contextChoices']['personalContext']['contacts'],[])
        restored=revalidate_session({'aid':'1','state':state},self.library)
        self.assertEqual(restored['state']['contextChoices']['legacyPersonalContext'],personal)

    def test_added_people_ignore_legacy_filters_and_use_live_evidence(self):
        from research_tools import ResearchTools
        from context_selection import revalidate_session
        tools=ResearchTools(lambda *_:[],lambda aid:{'name':f'Person {aid}'},lambda *_:[],library=self.library,self_id='3')
        tools.publication_scope='selected';tools.selected_publication_refs=[]
        tools.publication_filters=[{'author_id':'1','affiliation':'invalid-old-filter'}]
        person=tools.read_context('3',['1'],[])['selected_people'][0]
        self.assertEqual({p['work_id'] for p in person['papers']},{'W1001','W1003'})
        self.assertEqual(tools.explore_coauthors('1','','','',None,None)['status'],'ok')
        choices=revalidate_session({'aid':'3','state':{'contextChoices':{
            'publicationScope':'selected','selectedPapers':[{'author_id':'1','work_id':'W1001'}],
            'publicationFilters':[{'author_id':'1','affiliation':'invalid-old-filter'}],
            'personalContext':{'topics':['clinical phenotyping'],'useInterests':True,'contacts':[]}
        }}},self.library)['state']['contextChoices']
        self.assertEqual(choices['selectedPapers'],[])
        self.assertEqual(choices['publicationFilters'],[])
        self.assertEqual(choices['publicationScope'],'selected')
        self.assertEqual(choices['personalContext']['topics'],['clinical phenotyping'])
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO excluded_links VALUES('test-v1',1,'W1003')")
        self.assertEqual([p['work_id'] for p in tools.read_context('3',['1'],[])['selected_people'][0]['papers']],['W1001'])

    def test_selected_context_is_live_and_automatic_papers_do_not_migrate(self):
        from context_selection import resolve_references, revalidate_session
        ref={'author_id':'2','work_id':'W1001'}
        self.assertEqual(resolve_references(self.library,[ref])[0]['work_id'],'W1001')
        recent={'aid':'2','state':{'contextChoices':{'paperScope':'profile','paperTitles':['Clinical phenotyping with health records']}}}
        self.assertEqual(revalidate_session(recent,self.library)['state']['contextChoices']['selectedPapers'],[])
        explicit={'focal_author_id':'2','state':{'contextChoices':{'paperScope':'chosen','paperTitles':['Clinical phenotyping with health records']}}}
        self.assertEqual(revalidate_session(explicit,self.library)['state']['contextChoices']['selectedPapers'][0]['work_id'],'W1001')
        with sqlite3.connect(self.state) as db: db.execute("INSERT INTO excluded_links VALUES('test-v1',2,'W1001')")
        self.assertEqual(resolve_references(self.library,[ref]),[])
        self.assertEqual(resolve_references(self.library,[],['Clinical phenotyping with health records'],'2'),[])

    def test_read_context_uses_eligible_papers_or_explicit_selection(self):
        from research_tools import ResearchTools
        tools=ResearchTools(lambda *_:[],lambda aid:{'name':f'Person {aid}',
            'topics':['clinical phenotyping'],'papers':[{'Title':'Injected browser title'}]},lambda *_:[],library=self.library)
        initial=tools.read_context('1',['2'],[])
        self.assertEqual(initial['profile_context']['topics'],['clinical phenotyping'])
        self.assertEqual([p['work_id'] for p in initial['profile_context']['papers']],['W1001','W1003'])
        self.assertEqual([p['work_id'] for p in initial['selected_people'][0]['papers']],['W1001'])
        self.assertEqual(initial['selected_publications'],[])
        tools.selected_publication_refs=[{'author_id':'1','work_id':'W1001'}]
        tools.publication_scope='selected'
        chosen=tools.read_context('1',[],[])
        self.assertEqual([p['work_id'] for p in chosen['profile_context']['papers']],['W1001'])
        with sqlite3.connect(self.state) as db: db.execute("INSERT INTO excluded_links VALUES('test-v1',1,'W1001')")
        self.assertEqual(tools.read_context('1',[],[])['selected_publications'],[])

    def test_selected_coauthors_and_empty_restored_scope_never_broaden(self):
        from context_selection import revalidate_session
        from research_tools import ResearchTools
        self.assertEqual([p['author_id'] for p in explore(self.library,'1',work_ids=['W1003'])['people']],['4'])
        self.assertEqual([p['author_id'] for p in explore(self.library,'1',work_ids=['W1001'])['people']],['2'])
        self.assertEqual(explore(self.library,'1',work_ids=[])['people'],[])
        self.assertEqual(explore(self.library,'1')['total'],2)
        session={'aid':'1','state':{'contextChoices':{'publicationScope':'selected',
            'selectedPapers':[{'author_id':'1','work_id':'W1001'}],
            'publicationFilters':[{'author_id':'1','affiliation':'all'}]}}}
        with sqlite3.connect(self.state) as db: db.execute("INSERT INTO excluded_links VALUES('test-v1',1,'W1001')")
        choices=revalidate_session(session,self.library)['state']['contextChoices']
        self.assertEqual(choices['selectedPapers'],[])
        self.assertEqual(choices['publicationScope'],'selected')
        self.assertEqual(choices['publicationFilters'],session['state']['contextChoices']['publicationFilters'])
        tools=ResearchTools(lambda *_:[],lambda aid:{'name':f'Person {aid}'},lambda *_:[],library=self.library,self_id='1')
        tools.publication_scope='selected'; tools.selected_publication_refs=[]
        self.assertEqual(tools.explore_coauthors('','','','',None,None,10)['status'],'needs_selection')

    def test_explicit_catalog_lookup_is_independent_of_personal_background(self):
        from research_tools import ResearchTools
        # Author 2 wrote W1001 with the focal author and W1002 independently.
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1002',2,2,'confirmed')")
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'},
                              lambda *_: [], library=self.library, self_id='1')
        tools.publication_scope = 'selected'
        for selected in ([], [{'author_id': '1', 'work_id': 'W1001'}]):
            with self.subTest(selected=selected):
                tools.calls.clear()
                tools.selected_publication_refs = selected
                own = tools.list_author_publications('')
                self.assertEqual([p['work_id'] for p in own['papers']], ['W1001', 'W1003'])
                self.assertEqual(own['total'], 2)
                self.assertIsNone(own['next_offset'])
                self.assertTrue(all(p['evidence_id'] in tools.bibliography_evidence_ids for p in own['papers']))
                coauthor = tools.list_author_publications('2')
                self.assertEqual({p['work_id'] for p in coauthor['papers']}, {'W1001', 'W1002'})
                network = tools.explore_coauthors('', '', '', '', None, None, publication_basis='author_catalog')
                self.assertEqual({p['author_id'] for p in network['people']}, {'2', '4'})
                self.assertIsNone(network['filters']['work_ids'])
                self.assertEqual(network['filters']['publication_basis'], 'author_catalog')
                restricted = tools.explore_coauthors('', '', '', '', None, None, publication_basis='chat_background')
                self.assertEqual([p['author_id'] for p in restricted['people']], ['2'] if selected else [])
                background = tools.read_context('1', [], [])
                self.assertEqual([p['work_id'] for p in background['profile_context']['papers']],
                                 [p['work_id'] for p in selected])
        # Even an explicit complete catalog request honors reviewed authorship.
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO excluded_links VALUES('test-v1',1,'W1003')")
        self.assertEqual([p['work_id'] for p in tools.list_author_publications('')['papers']], ['W1001'])

    def test_coauthor_bibliography_compares_reviewed_work_ids_before_paging(self):
        from research_tools import ResearchTools
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'}, lambda *_: [],
                              self_id='1', library=self.library)
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = [{'author_id': '1', 'work_id': 'W1001'}]
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1003',2,2,'confirmed')")
            db.execute("INSERT INTO paper_authors VALUES('W1003',2,3,'confirmed')")
            db.execute("UPDATE papers SET title='Exact same title' WHERE work_id IN ('W1001','W1003')")
            for i in range(21):
                work = f'W{2000+i}'
                db.execute('INSERT INTO papers(work_id,title,year) VALUES(?,?,?)', (work, 'Another paper', 2021))
                db.execute("INSERT INTO paper_authors VALUES(?,2,1,'confirmed')", (work,))
        shared = tools.list_author_publications('2', authorship='shared_with_me')
        self.assertEqual(shared['total'], 2)
        self.assertEqual([(p['work_id'], p['catalog_authorship']) for p in shared['papers']],
                         [('W1001','shared'), ('W1003','shared')])
        other = tools.list_author_publications('2', authorship='without_me')
        self.assertEqual((other['total'], len(other['papers']), other['next_offset']), (21, 20, 20))
        tail = tools.list_author_publications('2', offset=20, authorship='without_me')
        remaining = [*other['papers'], *tail['papers']]
        self.assertTrue(all(p['catalog_authorship'] == 'not_recorded_together' for p in remaining))
        self.assertTrue({p['work_id'] for p in remaining}.isdisjoint({'W1001', 'W1003'}))
        all_records = tools.list_author_publications('2')
        self.assertEqual(all_records['total'], 23)
        self.assertTrue(all_records['authorship_comparison_available'])
        self.assertEqual(tools.list_author_publications('2', from_year=2025, authorship='without_me')['total'], 0)
        with patch.object(self.library, 'eligible_work_ids', wraps=self.library.eligible_work_ids) as eligible:
            actual = self.library.visible_work_ids
            eligible.side_effect = lambda aid: actual(aid) - ({'W1003'} if aid == '1' else set())
            self.assertEqual(tools.list_author_publications('2', to_year=2020)['papers'][0]['catalog_authorship'], 'unconfirmed')
            self.assertEqual(tools.list_author_publications('2', to_year=2020, authorship='without_me')['total'], 0)
        tools.self_id = '99'
        self.assertEqual(tools.list_author_publications('2', authorship='without_me')['status'], 'comparison_unavailable')

    def test_catalog_bibliography_respects_requested_years_and_publication_affiliation(self):
        from research_tools import ResearchTools
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'},
                              lambda *_: [], library=self.library, self_id='1')
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1002',2,2,'confirmed')")
        self.assertEqual([p['work_id'] for p in tools.list_author_publications('', to_year=2020)['papers']], ['W1003'])
        self.assertEqual(tools.list_author_publications('2', to_year=2024, institution='Clinical Institute')['total'], 0)
        narrowed = tools.list_author_publications('2', from_year=2025, to_year=2025, institution='clinical institute')
        self.assertEqual([p['work_id'] for p in narrowed['papers']], ['W1001'])
        unknown = tools.list_author_publications('2', institution='Some other place')
        self.assertEqual(unknown, {'status': 'unknown_affiliation', 'papers': [],
                                   'available_institutions': ['Clinical Institute']})

    def test_publication_catalog_paginates_and_requires_a_resolvable_researcher(self):
        from research_tools import ResearchTools
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': 'Focal person'} if aid == '1' else {},
                              lambda *_: [], library=self.library)
        self.assertEqual(tools.list_author_publications('')['status'], 'needs_person')
        self.assertEqual(tools.list_author_publications('99')['status'], 'not_found')
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1001',1,2,'confirmed')")
            for i in range(20):
                work = f'W{2000+i}'
                db.execute('INSERT INTO papers(work_id,title,year) VALUES(?,?,?)', (work, f'Paper {i}', 2021))
                db.execute("INSERT INTO paper_authors VALUES(?,1,1,'confirmed')", (work,))
        first = tools.list_author_publications('1')
        last = tools.list_author_publications('1', first['next_offset'])
        self.assertEqual((first['total'], first['next_offset'], last['next_offset']), (22, 20, None))
        self.assertEqual(len({p['work_id'] for p in [*first['papers'], *last['papers']]}), 22)

    def test_coauthor_counts_deduplicate_authorship_links(self):
        with sqlite3.connect(self.path/'papers.sqlite') as db:
            db.execute("INSERT INTO paper_authors VALUES('W1001',2,2,'unrecognised')")
        result=explore(self.library,'1',work_ids=['W1001'])
        self.assertEqual(result['people'][0]['shared_paper_count'],1)
        self.assertEqual(len(result['people'][0]['matched_papers']),1)

    def test_obsolete_context_filter_requires_a_new_selection(self):
        from context_selection import revalidate_session
        session={'aid':'1','state':{'contextChoices':{'publicationScope':'eligible',
            'publicationFilters':[{'author_id':'1','affiliation':'removed-institution'}]}}}
        choices=revalidate_session(session,self.library)['state']['contextChoices']
        self.assertEqual(choices['selectedPapers'],[])
        self.assertEqual(choices['publicationScope'],'selected')
        self.assertEqual(choices['publicationFilters'],[])

    def test_approval_without_orcid_preserves_catalog_fallback(self):
        with sqlite3.connect(self.state) as db:
            db.executescript('''CREATE TABLE paper_decisions(author_id INTEGER,work_id TEXT,visible INTEGER);
                CREATE TABLE affiliation_reviews(author_id INTEGER,group_id TEXT,state TEXT,override_json TEXT);
                INSERT INTO paper_decisions VALUES(1,'W1001',1);''')
        self.assertEqual(self.library.eligible_work_ids('1'),{'W1001','W1003'})
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO affiliation_reviews VALUES(1,'clinical','approved',?)",
                (json.dumps({'institution':'Clinical Institute','source':'owner_approved'}),))
        self.assertEqual(self.library.eligible_work_ids('1'),{'W1001','W1003'})

    def test_actual_orcid_affiliations_filter_evidence_without_empty_fallback(self):
        from context_selection import resolve_references
        from research_tools import ResearchTools
        (self.path/'author_metadata.json').write_text(json.dumps([{'id':1,'orcid':'record-id',
            'affiliations':[{'institution':'Clinical Institute','source':'orcid','is_current':True}]}]))
        with sqlite3.connect(self.path/'papers.sqlite') as db:
            db.execute("INSERT INTO publication_groups VALUES(1,'clinical','Clinical Institute','','confirmed')")
            db.execute("INSERT INTO publication_affiliations VALUES(1,'W1001','clinical')")
        self.assertEqual(self.library.eligible_work_ids('1'),{'W1001'})
        self.assertEqual(self.library.topics('1'),['clinical phenotyping'])
        self.assertEqual(explore(self.library,'1')['people'][0]['author_id'],'2')
        self.assertEqual(resolve_references(self.library,[{'author_id':'1','work_id':'W1003'}]),[])
        self.assertEqual(resolve_references(self.library,[{'author_id':'1','work_id':'W1001'}],filters=[{'author_id':'1','affiliation':'removed'}]),[])
        tools=ResearchTools(lambda *_:[],lambda aid:{'name':f'Person {aid}'},lambda *_:[],library=self.library,self_id='1')
        self.assertEqual([p['work_id'] for p in tools.read_person_evidence('1','ocean')['person']['papers']],['W1001'])
        # A real ORCID affiliation with no matching printed institution stays empty.
        (self.path/'author_metadata.json').write_text(json.dumps([{'id':1,
            'affiliations':[{'institution':'Unmatched University','source':'orcid','is_current':True}]}]))
        fresh=PaperLibrary.open(str(self.path))
        self.assertEqual(fresh.publication_page('1')['papers'],[])
        self.assertEqual(explore(fresh,'1')['people'],[])

    def test_pasted_title_of_a_catalog_paper_excludes_its_authors(self):
        pasted=audience(self.library,None,'','Clinical phenotyping with health records','')
        self.assertEqual(pasted['excluded_source_authors'],[1,2])
        self.assertEqual([p['author_id'] for p in pasted['people']],['3'])
        self.assertEqual(pasted['source_paper']['work_id'],'W1001')
        # A pasted title with a new abstract still excludes the catalog paper's authors.
        again=audience(self.library,None,'','Clinical phenotyping with health records','clinical phenotyping')
        self.assertNotIn('1',[p['author_id'] for p in again['people']])
        # A new paper that is not in the catalog excludes no one.
        new=audience(self.library,None,'','A brand new study of clinical phenotyping systems','clinical phenotyping')
        self.assertEqual(new['excluded_source_authors'],[])
        with self.assertRaises(ValueError): explore(self.library,1,from_year=2025,to_year=2024)

    def test_coauthor_card_keeps_all_three_shared_papers_including_same_title_records(self):
        from research_tools import ResearchTools
        from research_agent import ShortlistEntry, render_answer
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("UPDATE papers SET doi='10.1000/original' WHERE work_id='W1001'")
            for work, doi in [('W1004', '10.1000/first'), ('W1005', '10.1000/second')]:
                db.execute('INSERT INTO papers(work_id,title,year,doi) VALUES(?,?,?,?)',
                           (work, 'Two published versions share this title', 2022, doi))
                db.executemany("INSERT INTO paper_authors VALUES(?,?,1,'confirmed')",
                               [(work, 1), (work, 2)])
        tools = ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'},
                              lambda *_: [], library=self.library, self_id='1')
        found = tools.explore_coauthors('', '', '', '', None, None, publication_basis='author_catalog')
        result = render_answer(self._answer('Here are your recorded coauthors.'), tools)
        papers = result['shortlist'][0]['papers']
        self.assertEqual({(p['work_id'], p['url']) for p in papers},
                         {('W1001', 'https://doi.org/10.1000/original'),
                          ('W1004', 'https://doi.org/10.1000/first'), ('W1005', 'https://doi.org/10.1000/second')})

        # An explicit card can cite one of the joint papers for its explanation.
        # A separate valid paper by that coauthor still does not belong on this card.
        third = next(p for p in found['people'][0]['papers'] if p['work_id'] == 'W1005')
        unrelated = tools._remember_paper('2', {'Title': 'Another paper', 'work_id': 'W9000'})
        for citations in ([third['evidence_id']], [third['evidence_id'], unrelated['evidence_id']]):
            entry = ShortlistEntry(author_id='2', why='These authors have a recorded joint publication.',
                                   evidence_ids=citations)
            explicit = render_answer(self._answer('Recorded coauthors.', shortlist=[entry]), tools)
            self.assertEqual([c['author_id'] for c in explicit['shortlist']], ['2'])
            card = explicit['shortlist'][0]
            self.assertEqual([p['work_id'] for p in card['papers']], ['W1005', 'W1001', 'W1004'])
            if len(citations) == 1:
                self.assertEqual(card['why'], entry.why)

    def test_prose_only_model_answer_still_publishes_grounded_explore_cards(self):
        from research_tools import ResearchTools
        from research_agent import ResearchAnswer,AnswerBlock,AnswerPart,render_answer
        details=lambda aid:{'name':f'Person {aid}','affiliation':'Institute','papers':[], 'is_bridge2ai_member':True}
        tools=ResearchTools(lambda *_:[],details,lambda *_:[],library=self.library)
        tools.explore_coauthors('1','','','',2021,None)
        answer=ResearchAnswer(blocks=[AnswerBlock(kind='general',person_ids=[],parts=[AnswerPart(text='Here are the shared-paper matches.',evidence_ids=[])])],
            shortlist=[],shortlist_kind='researchers',shortlist_title='',result_update='keep',task_goal='',task_requirements=[],suggested_followups=[])
        rendered=render_answer(answer,tools)
        self.assertEqual([p['author_id'] for p in rendered['shortlist']],['2'])
        self.assertEqual(rendered['shortlist'][0]['papers'][0]['title'],'Clinical phenotyping with health records')
        self.assertTrue(rendered['shortlist'][0]['is_bridge2ai_member'])
        self.assertEqual(rendered['result_update'],'replace')

    def _tools(self):
        from research_tools import ResearchTools
        return ResearchTools(lambda *_: [], lambda aid: {
            'name': f'Person {aid}', 'affiliation': 'Current Institution', 'papers': []
        }, lambda *_: [], library=self.library)

    def _answer(self, text, kind='general', person_ids=None, shortlist=None):
        from research_agent import ResearchAnswer, AnswerBlock, AnswerPart
        return ResearchAnswer(blocks=[AnswerBlock(kind=kind, person_ids=person_ids or [],
            parts=[AnswerPart(text=text, evidence_ids=[])])], shortlist=shortlist or [],
            shortlist_kind='researchers', shortlist_title='', result_update='keep',
            task_goal='', task_requirements=[], suggested_followups=[])

    def test_explore_requested_count_preserves_deterministic_order(self):
        tools = self._tools()
        full = tools.explore_coauthors('1', '', '', '', None, None)
        self.assertEqual(len(full['people']), 2)
        limited = tools.explore_coauthors('1', '', '', '', None, None, limit=1)
        self.assertEqual([p['author_id'] for p in limited['people']],
                         [full['people'][0]['author_id']])
        self.assertEqual(len(tools.result_people), 1)

    def test_chat_card_limit_and_full_map_count_are_distinct(self):
        from research_agent import ShortlistEntry, render_answer
        from research_tools import MAX_SHORTLIST_CARDS
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.executemany("INSERT INTO paper_authors VALUES('W1001',?,2,'unknown')",
                           [(aid,) for aid in range(10, 55)])
        tools = self._tools()
        result = tools.explore_coauthors('1', '', '', '', 2021, None, limit=20)
        self.assertEqual(result['total'], 46)
        self.assertEqual((result['limit'], len(result['people'])), (MAX_SHORTLIST_CARDS, MAX_SHORTLIST_CARDS))
        self.assertTrue(result['has_more'])
        text = ('The map shows these 20 entries. Each author has one shared paper. '
                'The map lists 46 researchers in total.')
        rendered = render_answer(self._answer(text), tools)
        self.assertEqual(len(rendered['shortlist']), 10)
        self.assertTrue(rendered['reply'].startswith('Showing 10 of 46 matching recorded coauthors.'))
        self.assertNotIn('these 20 entries', rendered['reply'])
        self.assertIn('one shared paper', rendered['reply'])
        self.assertIn('map lists 46 researchers', rendered['reply'])

        # A model may recommend a subset of the candidates. Count the final cards.
        first = result['people'][0]
        entry = ShortlistEntry(author_id=first['author_id'], why='A shared paper.',
                               evidence_ids=[first['papers'][0]['evidence_id']])
        subset = render_answer(self._answer(text, shortlist=[entry]), tools)
        self.assertEqual(len(subset['shortlist']), 1)
        self.assertTrue(subset['reply'].startswith('Showing 1 of 46'))
        self.assertNotIn('these 20 entries', subset['reply'])

        # The map retains every author, on independently paginated pages.
        ids = []
        for offset in range(0, 46, 14):
            page = explore_people(self.library, '1', coauthors_only=True, from_year=2021,
                                  offset=offset, limit=14)
            self.assertEqual(page['total'], 46)
            self.assertEqual(page['has_more'], offset + len(page['people']) < 46)
            ids.extend(p['author_id'] for p in page['people'])
        self.assertEqual(len(set(ids)), 46)
        self.assertEqual(ids[:10], [p['author_id'] for p in rendered['shortlist']])
        small = tools.explore_coauthors('1', '', '', '', 2021, None, limit=1)
        self.assertEqual((len(small['people']), small['total']), (1, 46))

    def test_promote_abstention_does_not_publish_nearest_papers(self):
        from research_agent import render_answer
        tools = self._tools()
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('W1001', '', '')
        self.assertTrue(tools.result_people)
        answer = self._answer('No directly relevant published work was found; I am not recommending anyone.')
        rendered = render_answer(answer, tools)
        self.assertNotIn('shortlist', rendered)
        self.assertEqual(rendered['result_update'], 'replace')

    def test_promote_abstention_after_explore_still_withholds_cards(self):
        from research_agent import render_answer
        tools = self._tools()
        tools.explore_coauthors('1', '', '', '', 2021, None)
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('W1001', '', '')
        rendered = render_answer(self._answer('No audience members have directly relevant work.'), tools)
        self.assertNotIn('shortlist', rendered)

    def test_positive_promote_keeps_cited_publication_and_own_author_exclusion(self):
        from research_agent import render_answer, ShortlistEntry
        tools = self._tools()
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('W1001', '', '')
        person = tools.result_people[0]
        entry = ShortlistEntry(author_id=person['author_id'], why='Their clinical phenotyping study addresses this topic.',
                               evidence_ids=[person['papers'][0]['evidence_id']])
        rendered = render_answer(self._answer('Potential audience based on published work.', shortlist=[entry]), tools)
        self.assertEqual([p['author_id'] for p in rendered['shortlist']], ['3'])
        self.assertEqual(rendered['shortlist'][0]['papers'][0]['title'], 'Portable clinical phenotyping systems')

    def test_empty_explore_is_an_answer_even_when_model_mislabels_summary(self):
        from research_agent import render_answer
        tools = self._tools()
        tools.read_person_evidence('1', '')
        tools.explore_coauthors('1', '', '', '', 2035, 2040)
        answer = self._answer('No shared publications were returned for this date range.', 'research', ['1'])
        rendered = render_answer(answer, tools)
        self.assertEqual(rendered['reply'], 'No recorded coauthors have papers on that topic.')
        self.assertNotIn('shortlist', rendered)
        self.assertEqual(rendered['citations'], [])
        self.assertEqual(rendered['result_update'], 'replace')

    def test_new_cards_avoid_duplicate_person_prose_but_followups_keep_it(self):
        from research_agent import render_answer, ShortlistEntry, AnswerBlock, AnswerPart
        tools = self._tools()
        with patch('paper_vectors.load_paper_index', return_value=None):
            tools.find_paper_audience('W1001', '', '')
        person = tools.result_people[0]
        evidence = person['papers'][0]['evidence_id']
        entry = ShortlistEntry(author_id='3', why='Their portable clinical phenotyping study addresses this topic.',
                               evidence_ids=[evidence])
        answer = self._answer('Potential audience based on published work.', shortlist=[entry])
        detail = 'Person 3 published work on portable clinical phenotyping.'
        answer.blocks.append(AnswerBlock(kind='research', person_ids=['3'],
                             parts=[AnswerPart(text=detail, evidence_ids=[evidence])]))
        rendered = render_answer(answer, tools)
        self.assertNotIn(detail, rendered['reply'])
        self.assertEqual(rendered['shortlist'][0]['why'], entry.why)
        # A question about an earlier person has no new result set: retain its answer.
        tools.result_people = None
        followup = render_answer(answer, tools)
        self.assertIn(detail, followup['reply'])
        self.assertNotIn('shortlist', followup)

    def test_local_paper_info_uses_printed_institutions_and_never_needs_network(self):
        tools = self._tools()
        with patch.object(tools, '_openalex_raw', side_effect=AssertionError('Local paper made a network call')):
            result = tools.get_paper_info('W1001')
            by_name = {author['name']: author for author in result['authors']}
            self.assertEqual(by_name['Person 1']['institutions'], [])
            self.assertEqual(by_name['Person 2']['institutions'], ['Clinical Institute'])
            self.assertTrue(all(person['affiliation'] == 'Current Institution' for person in result['catalog_people']))
            abstract = tools.read_abstracts([result['evidence_id']])['abstracts'][result['evidence_id']]
            self.assertEqual(abstract['abstract'], 'clinical phenotyping electronic records')
            exact = tools.get_paper_info('Clinical phenotyping with health records')
            self.assertEqual(exact['title'], result['title'])

    def test_local_title_lookup_does_not_attach_ambiguous_or_short_titles(self):
        self.assertIsNone(self.library.by_title('Ocean ecosystem biology'))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO papers SELECT 'W1004',title,abstract,year,venue,doi,doi_key,pmid,cited_by,primary_topic,primary_field,title_key FROM papers WHERE work_id='W1001'")
        self.assertIsNone(self.library.by_title('Clinical phenotyping with health records'))

    def test_legacy_title_index_rechecks_scientific_letters(self):
        alpha, beta = (f'The effect of {letter} on clinical response' for letter in ('α', 'β'))
        self.assertEqual(title_key(alpha), title_key(beta))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO papers(work_id, title, title_key, year) VALUES(?,?,?,2025)",
                       ('W4000', alpha, title_key(alpha)))
        self.assertIsNone(self.library.by_title(beta))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            db.execute("INSERT INTO papers(work_id, title, title_key, year) VALUES(?,?,?,2025)",
                       ('W4001', beta, title_key(beta)))
        self.assertEqual(self.library.by_title(alpha)['work_id'], 'W4000')
        self.assertEqual(self.library.by_title(beta)['work_id'], 'W4001')

    def test_legacy_title_index_handles_composed_and_decomposed_accents(self):
        nfc = "Les médicaments dans la vie de l'enfant"
        nfd = unicodedata.normalize("NFD", nfc)
        self.assertNotEqual(title_key(nfc), title_key(nfd))
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            for stored in (nfc, nfd):
                with self.subTest(stored=stored):
                    db.execute("DELETE FROM papers WHERE work_id='W4000'")
                    db.execute("INSERT INTO papers(work_id,title,title_key,year) VALUES(?,?,?,2004)",
                               ('W4000', stored, title_key(stored)))
                    db.commit()
                    for query in (nfc, nfd):
                        self.assertEqual(self.library.by_title(query, 2004)['work_id'], 'W4000')
            db.execute("INSERT INTO papers(work_id,title,title_key,year) VALUES(?,?,?,2004)",
                       ('W4001', nfc, title_key(nfc)))
        for query in (nfc, nfd):
            self.assertIsNone(self.library.by_title(query, 2004), 'Both works match the same title')

    def test_context_reads_displayed_paper_instead_of_newest_papers(self):
        with sqlite3.connect(self.path / 'papers.sqlite') as db:
            for index in range(3):
                work = f'W20{index}'
                db.execute("INSERT INTO papers(work_id,title,abstract,year) VALUES(?,?,?,2026)",
                           (work, f'New unrelated study {index}', 'unrelated methods'))
                db.execute("INSERT INTO paper_authors VALUES(?,2,1,'unknown')", (work,))
        tools = self._tools()
        result = tools.read_context('', [], ['2'], [{'author_id': '2', 'papers': [{
            'title': 'Clinical phenotyping with health records', 'year': '2025',
            'abstract': 'An invented browser abstract',
        }]}])
        papers = result['displayed_people_in_order'][0]['papers']
        self.assertEqual([paper['title'] for paper in papers], ['Clinical phenotyping with health records'])
        abstract = tools.read_abstracts([papers[0]['evidence_id']])['abstracts'][papers[0]['evidence_id']]
        self.assertEqual(abstract['abstract'], 'clinical phenotyping electronic records')
        self.assertIsNone(tools.result_people)  # Reading prior cards must not replace them.

    def test_context_retains_all_ten_displayed_people_in_order(self):
        displayed = [str(aid) for aid in range(1, 11)]
        context = self._tools().read_context('', displayed, displayed,
            [{'author_id': aid, 'papers': []} for aid in displayed])
        self.assertEqual([p['author_id'] for p in context['displayed_people_in_order']], displayed)
        self.assertEqual(len(context['selected_people']), 8)

    def test_context_does_not_trust_supplied_paper_authorship(self):
        result = self._tools().read_context('', [], ['3'], [{'author_id': '3', 'papers': [{
            'work_id': 'W1001', 'title': 'Clinical phenotyping with health records',
        }]}])
        self.assertEqual(result['displayed_people_in_order'][0]['papers'], [])

    def test_context_withholds_displayed_paper_after_live_correction(self):
        with sqlite3.connect(self.state) as db:
            db.execute("INSERT INTO excluded_links VALUES('test-v1',2,'W1001')")
        result = self._tools().read_context('', [], ['2'], [{'author_id': '2', 'papers': [{
            'work_id': 'W1001', 'title': 'Clinical phenotyping with health records',
        }]}])
        self.assertEqual(result['displayed_people_in_order'][0]['papers'], [])


if __name__ == '__main__': unittest.main()
