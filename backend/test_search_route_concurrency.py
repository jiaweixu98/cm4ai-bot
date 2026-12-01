"""Exercise the deployed search and health route functions without loading a second index."""
import ast
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field


class SearchRouteConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.calls = []
        self.app = FastAPI()
        self.addCleanup(self.release.set)
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(sys.modules, {"data_loader": SimpleNamespace(LOCAL_DATA_DIR=directory)}))
        self.row = {"author_id":"42", "name":"Example", "affiliation":"Institute",
                    "is_bridge2ai_member":True, "retrieval_score":0.75, "papers":[{"Title":"Sample study"}]}

        def retrieve(query, aid, top_k, **options):
            self.calls.append((query, aid, top_k, options))
            if query == "hold":
                self.started.set()
                self.release.wait(1.5)
                self.finished.set()
            if query == "outage":
                raise HTTPException(503, "Catalog unavailable")
            return [("42", 0.75)]

        self.space = {
            "app":self.app, "SearchRequest":None, "ResearchPlan":dict, "Field":Field, "BaseModel":BaseModel,
            "Request":Request, "HTTPException":HTTPException, "time":time, "asyncio":asyncio, "os":os, "json":json,
            "load_author_nodes":lambda:{}, "load_paper_library":lambda:True,
            "_is_linked_author_id":lambda aid: aid.isdigit(), "_retrieve_candidates":retrieve,
            "_serialize_search_candidate":lambda aid,score,nodes:dict(self.row),
            "_attach_matched_papers":lambda people,query:people, "_log_matrix_search":Mock(),
            "_model_encode":lambda q:None,
            "SNAPSHOT_VERSION":"fixture-release", "BRIDGE_INTERNAL_API_TOKEN":"", "Path":Path,
            "_build_author_preview_embedding":lambda *_:([SimpleNamespace(tolist=lambda:[0.5])],"topic"),
            "np":SimpleNamespace(ndarray=object), "BRIDGE2AI_ONLY_SEARCH_DEPTH":4,
            "load_embeddings_and_index":lambda:(["42","13"],SimpleNamespace(ntotal=2)),
            "load_core_index":lambda:(["42","13"],SimpleNamespace(ntotal=2)),
            "Retriever":lambda ids,index:SimpleNamespace(search=lambda _,depth:list(zip(ids,[1/3,.5]))[:depth]),
            "_is_bridge2ai_member":lambda aid,nodes:True,
            "_get_author_details":lambda aid:self.row,
            "_search_worker":asyncio.BoundedSemaphore(1), "_search_waiters":asyncio.BoundedSemaphore(1),
            "_SEARCH_QUEUE_TIMEOUT":.1,
        }
        names = {"SearchRequest","_preview_similar_authors","_search_people","_search_finished","_run_people_search","search","search_outside_network","health",
                 "AuthorPreviewPaper","AuthorPreviewRequest","author_preview","_load_snapshot_version"}
        source = ast.parse(Path(__file__).with_name("main.py").read_text())
        definitions = [node for node in source.body if getattr(node,"name","") in names]
        exec(compile(ast.Module(body=definitions,type_ignores=[]), "<deployed search routes>", "exec"), self.space)

    async def request(self, path, body=None, disconnect=None):
        messages = []
        sent_body = False
        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": json.dumps(body or {}).encode(), "more_body": False}
            if disconnect is not None and disconnect.is_set():
                return {"type": "http.disconnect"}
            await asyncio.Future()
        async def send(message):
            messages.append(message)
        scope = {"type":"http", "asgi":{"version":"3.0"}, "method":"POST" if body else "GET",
                 "path":path, "query_string":b"", "headers":[(b"content-type",b"application/json")],
                 "scheme":"http", "server":("local",80), "client":("127.0.0.1",1), "root_path":""}
        await self.app(scope, receive, send)
        headers = dict(messages[0]["headers"])
        data = b"".join(m.get("body",b"") for m in messages[1:])
        return SimpleNamespace(status_code=messages[0]["status"], json=lambda: json.loads(data), headers=headers)

    def post(self, path, query, disconnect=None, **options):
        return self.request("/api/"+path, {"query":query, **options}, disconnect)

    async def until(self, predicate):
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(.001)

    async def test_health_progresses_during_both_searches_and_payloads_match(self):
        for route in ("search","search-outside-network"):
            with self.subTest(route=route):
                self.started.clear()
                self.finished.clear()
                self.release.clear()
                search = asyncio.create_task(self.post(route, "hold", aid="7",team_member_ids=["13"]))
                try:
                    await self.until(self.started.is_set)
                    health = await self.request("/api/health")
                    self.assertEqual(health.json()["status"], "ok")
                    self.assertFalse(self.finished.is_set(), "health waited for synchronous search")
                finally:
                    self.release.set()
                    response = await search
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json(),{"candidates":[self.row],"total":1,"snapshot_version":"fixture-release"})
                self.assertEqual(self.calls[-1][-1], {"network_weighting":route=="search","exclude_collaborators":True,
                                 "exclude_author_ids":["13"],"team_member_ids":["13"]})
        mentor = await self.post("search","topic",bridge2ai_only=True,team_member_ids=["13"])
        self.assertEqual(mentor.json(),{"candidates":[self.row],"total":1,"snapshot_version":"fixture-release"})

    async def test_preview_and_both_search_routes_report_the_pinned_release(self):
        self.space["load_paper_library"] = Mock(side_effect=AssertionError("Read snapshot metadata during request"))
        preview = await self.request("/api/author-preview", {"full_name":"Research question","papers":[{"title":"topic"}]})
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["snapshot_version"], "fixture-release")
        for route in ("search", "search-outside-network"):
            response = await self.post(route, "topic")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["snapshot_version"], "fixture-release")

    def test_snapshot_version_sources_for_catalog_and_index_only_releases(self):
        manifest = Path(sys.modules["data_loader"].LOCAL_DATA_DIR) / "snapshot_manifest.json"
        self.space["load_paper_library"] = lambda: None
        load_version = self.space["_load_snapshot_version"]
        self.assertEqual(load_version(), "")
        manifest.write_text('{"snapshot_version":"index-release"}')
        self.assertEqual(load_version(), "index-release")
        self.space["load_paper_library"] = lambda: SimpleNamespace(snapshot_version="catalog-release")
        self.assertEqual(load_version(), "catalog-release")

    async def test_core_exclusions_fill_limit_in_eligible_rank_order(self):
        # Legacy indexes may contain several vectors per author. A membership
        # change can also leave a nonmember in a nominally core index.
        ids = ["42", "13", "88", "21_a", "21_b", "34", "55"]
        index = SimpleNamespace(ntotal=len(ids))
        self.space.update({
            "load_embeddings_and_index": lambda: (ids, index),
            "Retriever": lambda keys, _: SimpleNamespace(
                search=lambda query, depth: [(key, i / 10) for i, key in enumerate(keys[:depth])]),
            "_is_bridge2ai_member": lambda aid, _: aid != "88",
        })
        for core_index in [(ids, index), ([], None)]:
            with self.subTest(dedicated_index=bool(core_index[0])):
                self.space["load_core_index"] = lambda: core_index
                response = await self.post("search", "topic", aid="42", team_member_ids=["13","13"],
                                           bridge2ai_only=True, top_k=2)
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertEqual([row["author_id"] for row in payload["candidates"]], ["21", "34"])
                self.assertEqual(payload["total"], 2)
                self.assertAlmostEqual(payload["candidates"][0]["retrieval_score"], 1 / 1.3)
                self.assertEqual(payload["candidates"][0]["papers"], self.row["papers"])
                preview = self.space["_preview_similar_authors"](None, 2, True)[1]
                self.assertEqual([row["author_id"] for row in preview], ["42", "13"])
                empty = await self.post("search", "topic", aid="42", team_member_ids=["13","21","34","55"],
                                        bridge2ai_only=True, top_k=2)
                self.assertEqual(empty.json(), {"candidates": [], "total": 0, "snapshot_version":"fixture-release"})

    async def test_bounded_wait_fast_overflow_and_cancelled_request(self):
        active = asyncio.create_task(self.post("search","hold"))
        try:
            await self.until(self.started.is_set)
            waiting = asyncio.create_task(self.post("search-outside-network","cancelled wait"))
            await self.until(self.space["_search_waiters"].locked)
            overflow = await self.post("search","overflow")
            self.assertEqual(overflow.status_code,429)
            self.assertEqual(overflow.headers[b"retry-after"],b"2")
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
            active.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await active
            timeout = await self.post("search","timeout while old worker runs")
            self.assertEqual(timeout.status_code,429)
            self.assertEqual([call[0] for call in self.calls],["hold"])
        finally:
            self.release.set()
            await asyncio.gather(active,return_exceptions=True)
        await self.until(lambda: not self.space["_search_worker"].locked())
        self.assertEqual((await self.post("search","outage")).status_code,503)
        self.assertEqual((await self.post("search","success")).status_code,200)

    async def test_short_overlap_waits_and_disconnected_job_never_starts(self):
        for disconnect in (False,True):
            self.started.clear()
            self.release.clear()
            active = asyncio.create_task(self.post("search","hold"))
            try:
                await self.until(self.started.is_set)
                left = threading.Event()
                waiting = asyncio.create_task(self.post("search-outside-network","follow",disconnect=left))
                await self.until(self.space["_search_waiters"].locked)
                if disconnect:
                    left.set()
                self.release.set()
                response = await waiting
                self.assertEqual(response.status_code,499 if disconnect else 200)
            finally:
                self.release.set()
                await active
        self.assertEqual([call[0] for call in self.calls],["hold","follow","hold"])
