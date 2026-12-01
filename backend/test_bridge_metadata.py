import ast
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from bridge_metadata import BridgeMetadataClient, BridgeMetadataUnavailable, MetadataCache


def response(payload):
    return io.BytesIO(json.dumps(payload).encode())


class BridgeMetadataTests(unittest.TestCase):
    def setUp(self):
        self.client = BridgeMetadataClient('http://graph.local/api/catalog', 'http://graph.local/api/collaborators')

    def test_author_outage_recovers_on_next_request_without_false_absence(self):
        for error in [HTTPError('http://graph.local',503,'unavailable',{},None), URLError('offline'), ValueError('bad JSON')]:
            client = BridgeMetadataClient('http://graph.local/api/catalog', '')
            with patch('bridge_metadata.request.urlopen', side_effect=[error, response({'fullName':'Recovered author'})]) as opener:
                with self.assertRaises(BridgeMetadataUnavailable): client.author('42')
                self.assertEqual(client.author('42')['fullName'], 'Recovered author')
                self.assertEqual(client.author('42')['fullName'], 'Recovered author')
                self.assertEqual(opener.call_count,2)

    def test_confirmed_not_found_and_successful_empty_collaborators_are_cached(self):
        with patch('bridge_metadata.request.urlopen', side_effect=HTTPError('',404,'not found',{},None)) as opener:
            self.assertIsNone(self.client.author('42'))
            self.assertIsNone(self.client.author('42'))
            self.assertEqual(opener.call_count,1)
        with patch('bridge_metadata.request.urlopen', return_value=response({'collaborators':[]})) as opener:
            self.assertEqual(self.client.direct_collaborators('42'),[])
            self.assertEqual(self.client.direct_collaborators('42'),[])
            self.assertEqual(opener.call_count,1)

    def test_malformed_success_is_unavailable_not_missing(self):
        for payload in [None, [], {}, {'fullName':''}]:
            with patch('bridge_metadata.request.urlopen', return_value=response(payload)):
                with self.assertRaises(BridgeMetadataUnavailable): self.client.author('42')
        for payload in [None, [], {}, {'collaborators':None}, {'collaborators':[{'id':42}]}]:
            with patch('bridge_metadata.request.urlopen', return_value=response(payload)):
                with self.assertRaises(BridgeMetadataUnavailable): self.client.direct_collaborators('42')

    def test_failed_collaborator_lookup_does_not_cache_an_empty_exclusion(self):
        with patch('bridge_metadata.request.urlopen', side_effect=[URLError('offline'),response({'collaborators':[2,'-3']})]) as opener:
            with self.assertRaises(BridgeMetadataUnavailable): self.client.direct_collaborators('42')
            self.assertEqual(self.client.direct_collaborators('42'),['2','-3'])
            self.assertEqual(opener.call_count,2)

    def test_exclusion_consumer_fails_until_collaborators_are_available(self):
        # Run the production retrieval function with deterministic model/index adapters.
        source = ast.parse(Path(__file__).with_name('main.py').read_text())
        fn = next(n for n in source.body if getattr(n,'name','')=='_retrieve_candidates')
        namespace = dict(HTTPException=HTTPException, load_embeddings_and_index=lambda: (['2','3'],object()),
            Retriever=lambda *_: Mock(search=lambda *_:[('2',0),('3',1)]),
            _query_with_team_context=lambda *_:(None,None), _paper_people_scores=lambda *_:None,
            load_publication_counts=lambda:{'2':2,'3':2}, _is_linked_author_id=lambda _:True,
            load_knowledge_graph_nx=lambda:{},
            _get_bridge_direct_collaborators=self.client.direct_collaborators)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual retrieval>','exec'),namespace)
        retrieve = namespace['_retrieve_candidates']
        with patch('bridge_metadata.request.urlopen', side_effect=[URLError('offline'),response({'collaborators':['2']})]):
            with self.assertRaises(BridgeMetadataUnavailable): retrieve('topic','1',network_weighting=False)
            self.assertEqual(retrieve('topic','1',network_weighting=False), [('3',0.5)])


class MetadataCacheTests(unittest.TestCase):
    def test_expiration_evicts_other_keys_and_refreshes_source(self):
        now=[0.]
        cache=MetadataCache(ttl=60,clock=lambda:now[0])
        cache.put('one',{'name':'old'})
        now[0]=61.
        self.assertIs(cache.get('different'),...)
        self.assertEqual(len(cache._entries),0)
        cache.put('one',{'name':'new'})
        self.assertEqual(cache.get('one'),{'name':'new'})

    def test_entry_byte_bounds_and_caller_mutation_isolation(self):
        cache=MetadataCache(max_entries=2,max_bytes=60)
        value={'names':['a']}
        cache.put('one',value);value['names'].append('not cached')
        read=cache.get('one');read['names'].append('not shared')
        self.assertEqual(cache.get('one'),{'names':['a']})
        cache.put('two',{});cache.get('one');cache.put('three',{})
        self.assertIs(cache.get('two'),...)
        cache.put('large','x'*100)
        self.assertIs(cache.get('large'),...)
        self.assertLessEqual(cache._bytes,60)

    def test_parallel_reads_and_refreshes_remain_bounded(self):
        cache=MetadataCache(max_entries=8,max_bytes=1024)
        def update(i):
            cache.put(str(i),{'value':i})
            row=cache.get(str(i))
            self.assertTrue(row is ... or row=={'value':i})
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(update,range(300)))
        self.assertLessEqual(len(cache._entries),8)
        self.assertLessEqual(cache._bytes,1024)
        self.assertEqual(cache._bytes,sum(row[2] for row in cache._entries.values()))


class MetadataRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_author_route_returns_retryable_outage_then_recovers(self):
        from test_lookup_route_concurrency import LookupRouteConcurrencyTests
        client = BridgeMetadataClient('http://graph.local/api/catalog','')
        app = FastAPI()
        source = ast.parse(Path(__file__).with_name('main.py').read_text())
        names = {'unavailable_graph_metadata', 'author_details'}
        functions = [node for node in source.body if getattr(node,'name','') in names]
        def details(author_id):
            author = client.author(author_id)
            return {'name':author['fullName']} if author else {'name':'Unknown'}
        ns = dict(app=app,Request=Request,JSONResponse=JSONResponse,HTTPException=HTTPException,
                  BridgeMetadataUnavailable=BridgeMetadataUnavailable,_get_author_details=details)
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<actual routes>','exec'),ns)
        request = LookupRouteConcurrencyTests().request
        with patch('bridge_metadata.request.urlopen',side_effect=[URLError('offline'),response({'fullName':'Recovered'})]):
            status,payload = await request(app,'/api/author/42/details')
            self.assertEqual(status,503)
            self.assertIn('retry',payload['detail'].lower())
            self.assertEqual(await request(app,'/api/author/42/details'),(200,{'name':'Recovered'}))


if __name__=='__main__':
    unittest.main()
