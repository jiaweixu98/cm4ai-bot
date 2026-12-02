"""Keep map scans off the shared asyncio executor used for catalog reads and DNS."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from fastapi import HTTPException


class ExplorePool:
    def __init__(self, workers=2):
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="map-filter")
        self.slots = BoundedSemaphore(workers)

    async def run(self, fn, *args, **kwargs):
        if not self.slots.acquire(blocking=False):
            raise HTTPException(429, "Map filters are busy. Please retry shortly.",
                                headers={"Retry-After": "2"})
        try:
            job = self.executor.submit(fn, *args, **kwargs)
        except BaseException:
            self.slots.release()
            raise
        # A disconnected client can cancel the await, but not a running thread.
        # Release on the concurrent future, which tracks the actual scan.
        job.add_done_callback(lambda _: self.slots.release())
        return await asyncio.wrap_future(job)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
