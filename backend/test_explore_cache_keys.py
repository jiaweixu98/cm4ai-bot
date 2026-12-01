import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch
import paper_discovery
from geography import Geography


class ExploreCacheKeysTests(unittest.TestCase):
    def setUp(self):
        from test_paper_discovery import DiscoveryTests
        self.fixture=DiscoveryTests();self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.library=self.fixture.library

    def test_identical_unfiltered_requests_share_work_without_retaining_callbacks(self):
        with patch('paper_discovery._compute_explore_people',wraps=paper_discovery._compute_explore_people) as compute:
            results=[]
            for _ in range(4):
                def unused(_):raise AssertionError('Unfiltered queries must not read affiliations')
                results.append(paper_discovery.explore(self.library,'1',affiliation_lookup=unused,locations=object()))
            self.assertEqual(compute.call_count,1)
        self.assertTrue(all(result==results[0] for result in results))
        self.assertEqual(len(self.library._explore_cache),1)
        self.assertFalse(any(callable(value) for key in self.library._explore_cache for value in key))
        self.assertEqual(self.library._explore_bytes,sum(self.library._explore_sizes.values()))

    def test_institution_filters_keep_provider_identity_and_different_results(self):
        def approved(aid):return [{'institution':'Institute','trusted':True,'is_current':True}]
        def unavailable(aid):return []
        barrier=Barrier(2);real=paper_discovery._compute_explore_people
        def simultaneous(*args):barrier.wait(timeout=3);return real(*args)
        with patch('paper_discovery._compute_explore_people',side_effect=simultaneous) as compute, ThreadPoolExecutor(2) as pool:
            yes_future=pool.submit(paper_discovery.explore,self.library,'1',institution='Institute',affiliation_lookup=approved)
            no_future=pool.submit(paper_discovery.explore,self.library,'1',institution='Institute',affiliation_lookup=unavailable)
            yes,no=yes_future.result(),no_future.result()
            self.assertTrue(yes['people']);self.assertEqual(no['people'],[])
            self.assertEqual(compute.call_count,2)
        self.assertEqual(len(self.library._explore_cache),0)  # live affiliations are never retained

    def test_geography_filters_keep_location_provider_identity(self):
        def affiliations(aid):return [{'institution':'Institute','ror_id':'https://ror.org/012345678','trusted':True,'is_current':True}]
        def locations(country):return Geography({'012345678':{'country_code':country,'country_name':'United States' if country=='US' else 'Germany'}},live=None,version=country)
        barrier=Barrier(2);real=paper_discovery._compute_explore_people
        def simultaneous(*args):barrier.wait(timeout=3);return real(*args)
        with patch('paper_discovery._compute_explore_people',side_effect=simultaneous) as compute, ThreadPoolExecutor(2) as pool:
            yes_future=pool.submit(paper_discovery.explore,self.library,'1',geography='US',affiliation_lookup=affiliations,locations=locations('US'))
            no_future=pool.submit(paper_discovery.explore,self.library,'1',geography='US',affiliation_lookup=affiliations,locations=locations('DE'))
            yes,no=yes_future.result(),no_future.result()
            self.assertTrue(yes['people']);self.assertEqual(no['people'],[])
            self.assertEqual(compute.call_count,2)


if __name__=='__main__':unittest.main()
