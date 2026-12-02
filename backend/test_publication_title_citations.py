import unittest
from research_agent import AnswerBlock, AnswerPart, ResearchAnswer, _part_problem, render_answer
from research_tools import ResearchTools


class NamedPublicationTests(unittest.TestCase):
    def setUp(self):
        self.tools=ResearchTools(lambda *_:[],lambda *_:{},lambda *_:[])
        self.tools.evidence={'a':{'title':'Federated learning for clinical phenotype prediction'},
                             'b':{'title':'Fairness evaluation across distinct clinical research sites'}}

    def test_existing_but_wrong_citation_cannot_support_a_named_paper(self):
        part=AnswerPart(text='Recent work includes “Federated learning for clinical phenotype prediction”.',evidence_ids=['b'])
        block=AnswerBlock(kind='general',person_ids=[],parts=[part])
        self.assertEqual(_part_problem(block,part,self.tools),'named publication is not cited')

    def test_matching_reference_and_ordinary_quotes_remain_valid(self):
        for text in ['Read “Federated learning for clinical phenotype prediction”.',
                     'Consider “fairness across sites” as a research direction.']:
            part=AnswerPart(text=text,evidence_ids=['a'])
            block=AnswerBlock(kind='general',person_ids=[],parts=[part])
            self.assertIsNone(_part_problem(block,part,self.tools))

    def render(self, parts):
        answer = ResearchAnswer(
            blocks=[AnswerBlock(kind='general', person_ids=[], parts=parts)],
            shortlist=[], shortlist_kind='researchers', shortlist_title='',
            result_update='keep', task_goal='', task_requirements=[], suggested_followups=[],
        )
        return render_answer(answer, self.tools)

    def test_distinct_greek_letters_require_their_own_citations(self):
        alpha = 'The effect of α on clinical response'
        beta = 'The effect of β on clinical response'
        self.tools.evidence = {'a': {'title': alpha}, 'b': {'title': beta}}
        wrong = AnswerPart(text=f'Read “{alpha}”.', evidence_ids=['b'])
        block = AnswerBlock(kind='general', person_ids=[], parts=[wrong])
        self.assertEqual(_part_problem(block, wrong, self.tools), 'named publication is not cited')
        # Missing IDs can be recovered from the exact quoted title in either order.
        rendered = self.render([
            AnswerPart(text=f'Read “{beta}”.', evidence_ids=[]),
            AnswerPart(text=f'Then read “{alpha}”.', evidence_ids=[]),
        ])
        self.assertEqual([row['title'] for row in rendered['citations']], [beta, alpha])

    def test_title_recovery_requires_complete_words_and_nonempty_titles(self):
        self.tools.evidence = {
            'a': {'title': 'A clinical study of cell'},
            'b': {'title': '- - - - -'},
        }
        part = AnswerPart(text='A clinical study of cellular response could be a project.', evidence_ids=[])
        self.assertEqual(self.render([part])['citations'], [])

    def test_same_title_catalog_works_link_to_separate_publications(self):
        title = 'An analysis of machine learning in ophthalmology'
        self.tools.evidence = {
            'a': {'title': title, 'work_id': 'W1000', 'url': 'https://doi.org/10.1/first'},
            'b': {'title': title, 'work_id': 'W1001', 'url': 'https://doi.org/10.1/second'},
            'coauthor': {'title': title, 'openalex_id': 'https://openalex.org/W1000'},
        }
        rendered = self.render([AnswerPart(text=f'Read “{title}”.', evidence_ids=['a', 'b', 'coauthor'])])
        self.assertEqual([r['url'] for r in rendered['citations']],
                         ['https://doi.org/10.1/first', 'https://doi.org/10.1/second'])
        self.assertIn('[1] [2]', rendered['reply'])

    def test_a_title_alone_cannot_identify_which_same_title_work_was_meant(self):
        title = 'An analysis of machine learning in ophthalmology'
        self.tools.evidence = {'a': {'title': title, 'work_id': 'W1000'},
                               'b': {'title': title, 'work_id': 'W1001'}}
        rendered = self.render([AnswerPart(text='These records require review.', evidence_ids=[]),
                                AnswerPart(text=f'Read “{title}”.', evidence_ids=[])])
        self.assertEqual(rendered['citations'], [])
        self.assertNotIn(title, rendered['reply'])

    def test_only_explicitly_requested_personal_catalog_entries_gain_footnotes(self):
        self.tools.self_id = '1'
        self.tools.evidence = {'a': {'title': 'First publication', 'work_id': 'W1000', 'author_id': '1'},
                               'b': {'title': 'Related work', 'work_id': 'W1001', 'author_id': '1'}}
        self.tools.bibliography_evidence_ids.add('a')
        rendered = self.render([AnswerPart(text='First publication.', evidence_ids=['a']),
                                AnswerPart(text='Background material.', evidence_ids=['b'])])
        self.assertEqual([r['title'] for r in rendered['citations']], ['First publication'])

    def test_canonically_equivalent_accented_titles_share_a_reference(self):
        title = 'Clinical research at the café'
        self.tools.evidence = {'a': {'title': title}, 'b': {'title': title.replace('é', 'e\u0301')}}
        rendered = self.render([AnswerPart(text=f'Read “{title}”.', evidence_ids=['a', 'b'])])
        self.assertEqual(len(rendered['citations']), 1)
