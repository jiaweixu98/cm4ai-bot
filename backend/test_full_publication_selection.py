"""A chat's selection can span the person's entire reviewed publication record."""
import asyncio
import json
import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from context_models import ContextChoices
from context_selection import resolve_references, revalidate_session
from paper_discovery import explore_people
from paper_vectors import PaperVectors, SIMILAR_PAPERS
from research_tools import ResearchTools
import test_catalog_context as catalog_fixture
from test_similar_work_scope import ExactIndex


class FullSelectionTests(unittest.TestCase):
    def setUp(self):
        fixture = catalog_fixture.CatalogContextTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.library = fixture.library
        self.size = 3035
        work_ids = [f'W{100000 + index}' for index in range(self.size)]
        self.refs = [{'author_id': '1', 'work_id': work} for work in work_ids]
        with sqlite3.connect(fixture.fixture.path / 'papers.sqlite') as db:
            rows = [(work, f'Publication {i}', 2024) for i, work in enumerate(work_ids)]
            rows[-1] = (work_ids[-1], 'Pediatric retinopathy phenotype', 2010)
            db.executemany('INSERT INTO papers(work_id,title,year) VALUES(?,?,?)', rows)
            db.executemany("INSERT INTO paper_authors VALUES(?,1,1,'confirmed')", [(w,) for w in work_ids])
            db.execute("INSERT INTO paper_authors VALUES(?,77,2,'unknown')", [work_ids[-1]])

    def test_route_order_ownership_restore_and_empty_scope(self):
        supplied = [*self.refs, self.refs[0], {'author_id':'2','work_id':'W1001'},
                    {'author_id':'1','work_id':'W1002'}]
        constructor = self.fixture.main['ResolvePublicationsRequest']
        resolve = self.fixture.main['resolve_context_publications']
        result = asyncio.run(resolve(constructor(author_id='1', references=supplied)))
        expected = [r['work_id'] for r in self.refs]
        self.assertEqual([p['work_id'] for p in result['selected_publications']], expected)
        self.assertEqual(len(ContextChoices(selected_publications=self.refs).selected_publications), self.size)
        session = {'aid':'1', 'state':{'contextChoices':{'publicationScope':'selected','selectedPapers':supplied}}}
        restored = revalidate_session(session, self.library)['state']['contextChoices']
        self.assertEqual([p['work_id'] for p in restored['selectedPapers']], expected)
        for scope in ('selected', 'eligible'):
            session['state']['contextChoices'] = {'publicationScope':scope, 'selectedPapers':[]}
            restored = revalidate_session(session, self.library)['state']['contextChoices']
            self.assertEqual((restored['publicationScope'], restored['selectedPapers']), (scope, []))

    def test_model_sample_includes_tail_and_reports_total(self):
        tools = ResearchTools(lambda *_: [], lambda aid: {'name':'Test researcher'}, lambda *_: [], library=self.library, self_id='1')
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = resolve_references(self.library, self.refs, author_id='1')
        tools.context_question = 'Which selected study investigated retinopathy?'
        ctx = tools.read_context('1', [], [])
        self.assertEqual(ctx['selected_publication_count'], self.size)
        self.assertEqual(len(ctx['selected_publications']), 8)
        self.assertEqual(ctx['selected_publications'][0]['work_id'], self.refs[-1]['work_id'])
        self.assertEqual(tools._person('1', 'retinopathy', 1)['papers'][0]['work_id'], self.refs[-1]['work_id'])
        self.assertLess(len(json.dumps(ctx)), 15000)
        first = tools._remember_paper('1', {'Title':'Same title', 'work_id':'W10001'})
        second = tools._remember_paper('1', {'Title':'Same title', 'work_id':'W10002'})
        self.assertNotEqual(first['evidence_id'], second['evidence_id'])
        self.assertEqual((first['work_id'], second['work_id']), ('W10001', 'W10002'))

    def test_streamed_turn_reports_true_selection_scope_count_and_sample(self):
        from research_agent import stream_research_turn, _fallback_answer
        from test_agent_recovery import request
        req = request()
        req.aid = '1'
        req.user_input = 'Does my selection have a paper on retinopathy?'
        for scope, count in [('selected', self.size), ('eligible', 0)]:
            req.context_choices = ContextChoices(publication_scope=scope, selected_publications=self.refs)
            captured = []
            def run(_agent, model_input, **kwargs):
                captured.append(json.loads(model_input[-1]['content']))
                async def events():
                    if False:
                        yield
                return SimpleNamespace(final_output=_fallback_answer('Fixture response'), is_complete=True, stream_events=events)
            async def turn():
                with patch('research_agent.AsyncOpenAI', return_value=AsyncMock()), patch('research_agent.Runner.run_streamed', side_effect=run):
                    return [e async for e in stream_research_turn(req, self.fixture.service(), 'fixture-model')]
            asyncio.run(turn())
            self.assertEqual(captured[0]['publication_scope'], scope)
            self.assertEqual(captured[0]['selected_publication_count'], count)
            if scope == 'selected':
                self.assertEqual(captured[0]['selected_publications'][0]['work_id'], self.refs[-1]['work_id'])
                self.assertEqual(len(captured[0]['selected_publications']), 8)
                self.assertEqual(captured[0]['personal_publication_count'], self.size)
            else:
                self.assertEqual(captured[0]['selected_publications'], [])
                self.assertEqual(captured[0]['personal_publication_count'], self.size + 2)

    def test_duplicate_title_is_flagged_across_pages_for_both_catalogs(self):
        db_path = self.fixture.fixture.path / 'papers.sqlite'
        with sqlite3.connect(db_path) as db:
            db.execute("UPDATE papers SET title='Duplicate title', year=2025 WHERE work_id='W100000'")
            db.execute("UPDATE papers SET title='Duplicate title', year=2015 WHERE work_id='W100001'")
        for author in ('1', '-1'):
            if author == '-1':
                self.fixture.record['papers'] = [{'id':1,'title':'Duplicate title'}, {'id':2,'title':'Duplicate title'}]
            first = self.library.publication_page(author, query='Duplicate title', limit=1)['papers'][0]
            second = self.library.publication_page(author, query='Duplicate title', limit=1, offset=1)['papers'][0]
            self.assertNotEqual(first['work_id'], second['work_id'])
            self.assertIs(first['has_duplicate_title'], True)
            self.assertIs(second['has_duplicate_title'], True)
        one = self.library.publication_page('1', query='Pediatric retinopathy', limit=1)['papers'][0]
        self.assertIs(one['has_duplicate_title'], False)

    def test_map_coauthor_matches_only_tail_paper(self):
        def people(works):
            result = explore_people(self.library.snapshot, '1', [], '', '', '', None, None, True, 0, 50, work_ids=works)
            return {p['author_id'] for p in result['people']}
        work_ids = [p['work_id'] for p in self.refs]
        self.assertIn('77', people(work_ids))
        self.assertNotIn('77', people(work_ids[:-1]))
        self.assertEqual(people([]), set())
        self.assertIn('77', people(None))

    def test_curated_legacy_titles_are_resolved_without_per_paper_roundtrips(self):
        self.fixture.record['papers'] = [{'id':i+1,'title':f'Curated subject {i}'} for i in range(30)]
        titles = [p['title'] for p in self.fixture.record['papers']]
        selected = resolve_references(self.library, legacy_titles=titles, author_id='-1')
        self.assertEqual([p['title'] for p in selected], titles)
        self.fixture.lookup.assert_called_once()


class ExplicitVectorSelectionTests(unittest.TestCase):
    def test_selection_reaches_oldest_paper_across_search_batches(self):
        n = 2 * SIMILAR_PAPERS + 1
        ids = [f'W{100000 + i}' for i in range(n+1)]
        # The oldest focal paper is much closer to the candidate than every recent one.
        matrix = np.array([[10.+i] for i in range(n-1)] + [[0.], [.01]], dtype=np.float32)
        index = ExactIndex(matrix)
        index.search = Mock(wraps=index.search)
        vectors = PaperVectors(matrix, ids, index, {1:np.arange(n), 2:np.array([n])}, [[1]]*n+[[2]])
        library = Mock()
        library.eligible_work_ids.side_effect = lambda aid, *args: set(ids[:n]) if int(aid)==1 else {ids[-1]}
        library.owns.side_effect = lambda aid, work: int(aid)==1 and work in ids[:n]
        library.work.side_effect = lambda work: {'work_id':work, 'title':f'Study {work}', 'year':2010}
        rows = vectors.similar_work(1, library, {1}, 1, work_ids=ids[:n])
        self.assertEqual(rows[0]['your_work_id'], ids[n-1])
        self.assertEqual(rows[0]['their_work_id'], ids[n])
        self.assertEqual([len(call.args[0]) for call in index.search.call_args_list], [24, 24, 1])
