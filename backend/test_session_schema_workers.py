"""Exercise first-time chat storage from separate service workers on PostgreSQL."""
import multiprocessing
import os
import unittest
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

import session_store


def _start_worker(target, barrier):
    os.environ["DATABASE_URL"] = target
    barrier.wait(timeout=30)


def _first_turn(owner):
    turn = [{"role": "user", "content": "First question"}]
    session = session_store.create_chat_session(owner, "Researcher", "42", "", turn, {})
    return session_store.get_chat_session(session["id"], owner)["messages"]


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "Requires an isolated TEST_DATABASE_URL")
class SessionSchemaWorkerTests(unittest.TestCase):
    def test_concurrent_first_turns_on_a_fresh_schema(self):
        target = os.environ["TEST_DATABASE_URL"]
        if not urlsplit(target).path.rsplit("/", 1)[-1].startswith("tkg_concurrency_fix_"):
            self.fail("Use a disposable tkg_concurrency_fix_ database")
        schema = "chat_workers_" + uuid4().hex
        with psycopg.connect(target, autocommit=True) as admin:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            try:
                scoped_target = make_conninfo(target, options=f"-csearch_path={schema}")
                context = multiprocessing.get_context("spawn")
                workers = 4
                with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                         initializer=_start_worker,
                                         initargs=(scoped_target, context.Barrier(workers))) as pool:
                    saved = list(pool.map(_first_turn, (f"owner-{n}" for n in range(workers))))
                self.assertEqual(saved, [[{"role": "user", "content": "First question"}]] * workers)
            finally:
                admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
