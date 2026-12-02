"""Similar-work retrieval must use the same publication scope as the chat."""
import unittest
from unittest.mock import Mock

import numpy as np

from paper_vectors import PaperVectors
from research_tools import ResearchTools


class Library:
    def __init__(self):
        self.allowed = {'1': {'W1', 'W2'}, '2': {'W3'}, '3': {'W4'}}

    def canonical_author(self, author_id):
        return '1' if str(author_id) == '11' else str(author_id)

    def eligible_work_ids(self, author_id, affiliation='all'):
        allowed = set(self.allowed.get(str(author_id), set()))
        return allowed & {'W2'} if affiliation == 'older-institute' else allowed

    def visible_work_ids(self, author_id):
        return {'1': {'W1', 'W2'}, '2': {'W3'}, '3': {'W4'}}[str(author_id)]

    def owns(self, author_id, work_id):
        return work_id in self.visible_work_ids(author_id)

    def work(self, work_id):
        return {'work_id': work_id, 'title': f'Research topic {work_id}', 'year': 2024}

    def publication_page(self, author_id, **kwargs):
        return {'papers': [self.work(work) for work in sorted(self.eligible_work_ids(author_id))]}


class ExactIndex:
    def __init__(self, matrix):
        self.matrix, self.ntotal = matrix, len(matrix)

    def search(self, queries, depth):
        distances = ((queries[:, None, :] - self.matrix[None, :, :]) ** 2).sum(axis=-1)
        indices = np.argsort(distances, axis=1)[:, :depth]
        return np.take_along_axis(distances, indices, axis=1), indices


def vectors():
    # W3 is far from the first focal paper, very close to the second one.
    matrix = np.asarray([[0., 0.], [1., 0.], [1.01, 0.], [.1, 0.]], dtype=np.float32)
    return PaperVectors(matrix, ['W1', 'W2', 'W3', 'W4'], ExactIndex(matrix),
                        {1: np.asarray([0, 1]), 2: np.asarray([2]), 3: np.asarray([3])},
                        [[1], [1], [2], [3]])


class SimilarWorkScopeTests(unittest.TestCase):
    def setUp(self):
        self.library = Library()
        self.vector = vectors()

    def test_question_vectors_rank_only_eligible_publications(self):
        self.vector.embed = Mock(return_value=np.asarray([1., 0.], dtype=np.float32))
        # W2 is the strongest match, but only W1 is approved for this author.
        self.library.allowed['1'] = {'W1'}
        rows = self.vector.matching_papers('1', 'research topic', self.library, limit=1)
        self.assertEqual([p['work_id'] for p in rows], ['W1'])
        self.library.allowed['1'] = set()
        self.assertEqual(self.vector.matching_papers('1', 'research topic', self.library), [])

    def test_nearest_pair_is_kept_when_a_candidate_matches_multiple_focal_papers(self):
        rows = self.vector.similar_work(1, self.library, {1})
        self.assertEqual(rows[0]['author_id'], 2)
        self.assertEqual(rows[0]['your_work_id'], 'W2')

    def test_ineligible_focal_and_candidate_publications_are_not_used(self):
        self.library.allowed['1'] = {'W1'}
        self.library.allowed['3'] = set()
        rows = self.vector.similar_work(1, self.library, {1})
        self.assertEqual([row['author_id'] for row in rows], [2])
        self.assertEqual(rows[0]['your_work_id'], 'W1')

    def test_explicit_selection_and_affiliation_limit_query_papers(self):
        rows = self.vector.similar_work(1, self.library, {1}, work_ids=['W1'])
        self.assertTrue(rows)
        self.assertTrue(all(row['your_work_id'] == 'W1' for row in rows))
        rows = self.vector.similar_work(1, self.library, {1}, affiliation='older-institute')
        self.assertTrue(rows)
        self.assertTrue(all(row['your_work_id'] == 'W2' for row in rows))
        self.assertEqual(self.vector.similar_work(1, self.library, {1}, work_ids=[]), [])
        self.assertEqual(self.vector.similar_work(1, self.library, {1}, work_ids=['W1'], affiliation='older-institute'), [])

    def tools(self, callback):
        return ResearchTools(lambda *_: [], lambda aid: {'name': f'Person {aid}'},
                             lambda *_: [], similar=callback, library=self.library, self_id='1')

    def test_empty_selection_requests_selection_without_calling_unfiltered_lookup(self):
        callback = Mock(return_value=[])
        tools = self.tools(callback)
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = []
        self.assertEqual(tools.find_similar_work('')['status'], 'needs_selection')
        callback.assert_not_called()

    def test_chat_passes_selection_and_affiliation_for_canonical_viewer(self):
        callback = Mock(return_value=[])
        tools = self.tools(callback)
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = [{'author_id': '1', 'work_id': 'W2'}]
        tools.publication_filters = [{'author_id': '11', 'affiliation': 'older-institute'}]
        tools.find_similar_work('11')
        callback.assert_called_once_with('1', work_ids=['W2'], affiliation='older-institute')

    def test_other_person_does_not_inherit_viewer_selection(self):
        callback = Mock(return_value=[])
        tools = self.tools(callback)
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = []
        tools.find_similar_work('2')
        callback.assert_called_once_with('2', work_ids=None, affiliation='all')

    def test_explicit_full_catalog_similarity_keeps_the_background_for_later_queries(self):
        callback = Mock(return_value=[])
        tools = self.tools(callback)
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = [{'author_id': '1', 'work_id': 'W2'}]
        tools.publication_filters = [{'author_id': '11', 'affiliation': 'older-institute'}]
        tools.find_similar_work('11', 'author_catalog')
        callback.assert_called_once_with('1', work_ids=None, affiliation='all')
        tools.find_similar_work('', 'chat_background')
        callback.assert_called_with('1', work_ids=['W2'], affiliation='older-institute')

    def test_lookup_failure_is_not_reported_as_no_similar_research(self):
        tools = self.tools(Mock(side_effect=RuntimeError('backend unavailable')))
        self.assertEqual(tools.find_similar_work('')['status'], 'unavailable')

    def test_unavailable_catalog_never_replaces_empty_background_with_raw_papers(self):
        tools = ResearchTools(lambda *_: [], lambda _: {'name': 'Researcher One', 'papers': ['Raw title']},
                              lambda *_: [], self_id='1')
        tools.publication_scope = 'selected'
        self.assertEqual(tools.read_person_evidence('1', '')['person']['papers'], [])
        self.assertEqual(tools.list_author_publications('')['status'], 'unavailable')

    def test_selected_paper_outside_recent_page_is_still_readable(self):
        tools = self.tools(Mock(return_value=[]))
        tools.publication_scope = 'selected'
        tools.selected_publication_refs = [{'author_id': '1', 'work_id': 'W2'}]
        # The chosen paper can be older than the recent profile page.
        self.library.publication_page = Mock(return_value={'papers': [self.library.work('W1')]})
        result = tools.read_person_evidence('1', '')
        self.assertEqual([p['work_id'] for p in result['person']['papers']], ['W2'])

    def test_matched_paper_removed_after_retrieval_is_not_cited(self):
        callback = Mock(return_value=[{'author_id': '2', 'their_work_id': 'W3',
                                      'their_title': 'Research topic W3', 'your_work_id': 'W1'}])
        tools = self.tools(callback)
        self.library.allowed['2'] = set()
        self.assertEqual(tools.find_similar_work('')['people'], [])


if __name__ == '__main__':
    unittest.main()
