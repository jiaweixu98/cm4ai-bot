import asyncio
import json
import unittest
from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from conversation_starters import WORKFLOWS, StarterContext, StarterService, parse_result, starter_router


def rows(prefix="Demo"):
    return {key: {"description": f"{prefix} description for {key}", "question": f"What would help with {key}?"}
            for key in WORKFLOWS}


class StarterTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_same_owner_and_input_share_generation(self):
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def generate(context):
            calls.append(context)
            entered.set()
            await release.wait()
            return rows()

        svc = StarterService(generate)
        ctx = StarterContext(interests=["Retinal imaging", "Glucose forecasting"])
        first = asyncio.create_task(svc.suggestions("acct-A", ctx, lambda _:nullcontext()))
        await entered.wait()
        second = asyncio.create_task(svc.suggestions("acct-A", ctx, lambda _:nullcontext()))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        self.assertEqual(await second, rows())
        await svc.suggestions("acct-A", ctx, lambda _:nullcontext())
        self.assertEqual(len(calls), 1)
        await svc.suggestions("acct-B", ctx, lambda _:nullcontext())
        await svc.suggestions("acct-B", StarterContext(), lambda _:nullcontext())
        self.assertEqual(len(calls), 3)

    async def test_errors_retry_and_bounded_generation(self):
        model = AsyncMock(side_effect=[RuntimeError(), rows(), rows(), rows(), rows(), rows()])
        svc = StarterService(model)
        with self.assertRaises(HTTPException) as error:
            await svc.suggestions("a", StarterContext(), lambda _:nullcontext())
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(await svc.suggestions("a", StarterContext(), lambda _:nullcontext()), rows())
        for i in range(4):
            await svc.suggestions("a", StarterContext(interests=[str(i)]), lambda _:nullcontext())
        with self.assertRaises(HTTPException) as error:
            await svc.suggestions("a", StarterContext(interests=["different"]), lambda _:nullcontext())
        self.assertEqual(error.exception.status_code,429)

    def test_validate_content_and_public_route(self):
        with self.assertRaises(ValueError):
            parse_result(json.dumps({"mentor":rows()["mentor"]}))
        with self.assertRaises(ValueError):
            parse_result(json.dumps({key:rows()["mentor"] for key in WORKFLOWS}))
        self.assertEqual(parse_result(json.dumps(rows())), rows())
        with self.assertRaises(ValidationError):
            StarterContext(people=["person"] * 9)
        api = FastAPI()
        provider = AsyncMock(return_value=rows())
        api.include_router(starter_router(service=StarterService(provider)))
        with TestClient(api) as client:
            self.assertEqual(client.post("/api/conversation-starters",json={}).status_code,401)
            provider.assert_not_awaited()
            with patch("conversation_starters.validate_matrix_user_token", return_value={"account_id":"a","orcid":"user"}):
                response=client.post("/api/conversation-starters",json={"interests":["voice", "movement"]})
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()["workflows"],rows())
                self.assertEqual(response.headers["cache-control"],"private, no-store")


if __name__ == "__main__":
    unittest.main()
