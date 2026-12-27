"""Two research reads of one site, from a real local HTTP server through the production fetch."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from metaculus_bot.research.agentic import tools
from metaculus_bot.research.fetch_ladder import guard, run_cache


class _Site:
    def __init__(self) -> None:
        self.slow_started = asyncio.Event()
        self.release_slow = asyncio.Event()

    async def slow(self, request: web.Request) -> web.Response:
        self.slow_started.set()
        await self.release_slow.wait()
        return web.Response(text="year,value\n2025,3\n", content_type="text/csv")

    async def quick(self, request: web.Request) -> web.Response:
        return web.Response(text="year,value\n2026,7\n", content_type="text/csv")


@pytest.fixture
def site() -> _Site:
    return _Site()


@pytest.fixture
async def base_url(site: _Site, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_get("/slow.csv", site.slow)
    app.router.add_get("/quick.csv", site.quick)
    monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
    run_cache.clear()
    async with TestServer(app) as server:
        yield str(server.make_url("/"))
        site.release_slow.set()
    run_cache.clear()


async def test_a_slow_page_does_not_keep_the_next_page_of_its_site_waiting(base_url: str, site: _Site) -> None:
    slow = asyncio.create_task(tools.fetch(f"{base_url}slow.csv", ctx=tools.question_ladder_context()))
    await asyncio.wait_for(site.slow_started.wait(), timeout=5)

    quick = await asyncio.wait_for(tools.fetch(f"{base_url}quick.csv", ctx=tools.question_ladder_context()), timeout=5)
    slow_was_running = not slow.done()
    site.release_slow.set()
    finished = await slow

    assert slow_was_running
    assert "2026,7" in quick.content_markdown
    assert "2025,3" in finished.content_markdown
