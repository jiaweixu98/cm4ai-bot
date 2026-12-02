import asyncio
import concurrent.futures
import threading
import unittest

from fastapi import HTTPException

from explore_pool import ExplorePool


class ExploreIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_busy_or_cancelled_scans_leave_default_pool_free(self):
        pool = ExplorePool(workers=2)
        self.addCleanup(pool.close)
        release = threading.Event()
        self.addCleanup(release.set)
        loop = asyncio.get_running_loop()
        started = asyncio.Queue()

        def scan():
            loop.call_soon_threadsafe(started.put_nowait, True)
            release.wait(5)
            return 42

        # A single shared worker makes accidental use of it detectable.
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
        first, second = [asyncio.create_task(pool.run(scan)) for _ in range(2)]
        for _ in range(2):
            await asyncio.wait_for(started.get(), 1)
        self.assertEqual(await asyncio.wait_for(asyncio.to_thread(lambda: 1), 1), 1)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        with self.assertRaises(HTTPException) as busy:
            await pool.run(lambda: 0)
        self.assertEqual(busy.exception.status_code, 429)
        self.assertIn('Retry-After', busy.exception.headers)
        release.set()
        self.assertEqual(await second, 42)
        self.assertEqual(await pool.run(lambda: 3), 3)

    async def test_failed_work_returns_capacity(self):
        pool = ExplorePool(workers=1)
        self.addCleanup(pool.close)

        def fail():
            raise ValueError('invalid year range')

        with self.assertRaisesRegex(ValueError, 'year'):
            await pool.run(fail)
        self.assertEqual(await pool.run(pow, 2, 3), 8)
