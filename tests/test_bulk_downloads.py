"""Bulk data files, fetched the way the research loop fetches them, from a real local HTTP server.

The server decides how fast bytes arrive and what size it declares, and everything past that is the
production ladder, the real aiohttp client and its timeouts, and the question's workspace. The
limits are shrunk so each case takes a second or two.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from metaculus_bot.constants import RESEARCH_PAGE_FILE_BYTES
from metaculus_bot.research import workspace
from metaculus_bot.research.agentic import tools
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.fetch_ladder import direct_fetch, guard, run_cache, rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_FETCH_POLICY

_IDLE_LIMIT_S = 1.0
_ROWS_PER_CHUNK = 50
_CHUNKS = 15


class _FileHost:
    """Serves one file per path. ``release`` ends the responses that never finish on their own."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.steady_started = asyncio.Event()

    async def _start(self, request: web.Request, *, size: int | None = None) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/csv"})
        response.content_length = size
        await response.prepare(request)
        return response

    async def steady(self, request: web.Request) -> web.StreamResponse:
        """Slower overall than the idle limit, though never quiet for anything like that long."""
        response = await self._start(request)
        await response.write(b"year,value\n")
        self.steady_started.set()
        for _ in range(_CHUNKS):
            await asyncio.sleep(0.1)
            await response.write(b"2026,7\n" * _ROWS_PER_CHUNK)
        return response

    async def stalled(self, request: web.Request) -> web.StreamResponse:
        """Sends part of what it declared, then goes quiet."""
        response = await self._start(request, size=1_000_000)
        await response.write(b"2026,7\n" * int(request.query["rows"]))
        await self.release.wait()
        return response

    async def huge(self, request: web.Request) -> web.StreamResponse:
        """Declares the size it is asked to and sends nothing."""
        response = await self._start(request, size=int(request.query["size"]))
        await self.release.wait()
        return response

    async def small(self, request: web.Request) -> web.Response:
        return web.Response(text="year,value\n2026,7\n", content_type="text/csv")


@pytest.fixture
def host() -> _FileHost:
    return _FileHost()


@pytest.fixture
async def base_url(host: _FileHost, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    app = web.Application()
    for name in ("steady", "stalled", "huge", "small"):
        app.router.add_get(f"/{name}.csv", getattr(host, name))
    monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
    monkeypatch.setattr(direct_fetch, "RESOLUTION_SOURCE_HTTP_TIMEOUT", _IDLE_LIMIT_S)
    run_cache.clear()
    async with TestServer(app) as server:
        yield str(server.make_url("/"))
        host.release.set()
    run_cache.clear()


@asynccontextmanager
async def _question_workspace(path: Path) -> AsyncIterator[workspace.PythonWorkspace]:
    ws = workspace.PythonWorkspace(path)
    token = workspace.workspace.set(ws)
    try:
        yield ws
    finally:
        await ws.aclose()
        workspace.workspace.reset(token)


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The Wayback lookup, which holds nothing."""
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(rungs, "_wayback_snapshot_result", lookup)
    return lookup


async def test_a_slow_file_that_keeps_arriving_is_saved_and_counted_in_python(base_url: str, tmp_path: Path) -> None:
    async with _question_workspace(tmp_path) as ws:
        fetched = await tools.fetch(f"{base_url}steady.csv", ctx=tools.question_ladder_context())

        assert fetched.status == "ok", fetched
        counted = await run_python(f"print(sum(1 for _ in open({fetched.local_file!r})) - 1)", ws)
    assert int(counted.content_markdown) == _CHUNKS * _ROWS_PER_CHUNK


async def test_a_slow_file_does_not_hold_up_the_next_request_to_its_host(
    base_url: str, host: _FileHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard, "RESOLUTION_SOURCE_HTTP_TIMEOUT", 0.1)

    async with _question_workspace(tmp_path):
        slow = asyncio.create_task(tools.fetch(f"{base_url}steady.csv", ctx=tools.question_ladder_context()))
        await host.steady_started.wait()
        small = await tools.fetch(f"{base_url}small.csv", ctx=tools.question_ladder_context())
        slow_was_running = not slow.done()
        finished = await slow

    assert small.status == "ok", small
    assert slow_was_running
    assert finished.status == "ok", finished


async def test_a_cited_source_leaves_a_bulk_file_to_the_research_loop(base_url: str, tmp_path: Path) -> None:
    """The cited-source provider shares one short wall between a question's pages."""
    size = RESEARCH_PAGE_FILE_BYTES + 1
    async with _question_workspace(tmp_path), guard._get_session() as session:
        refused = await direct_fetch._fetch_direct(session, f"{base_url}huge.csv?size={size}", {}, LadderContext())

    assert refused.local_read_refused
    assert str(size) in (refused.download_error or "")


async def test_a_file_declared_over_the_limit_is_refused_with_its_size_before_it_downloads(
    base_url: str, tmp_path: Path, archive: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workspace, "RESEARCH_FILE_BYTES", 1_000_000)

    async with _question_workspace(tmp_path) as ws:
        refused = await tools.fetch(f"{base_url}huge.csv?size=5000000", ctx=tools.question_ladder_context())

    assert refused.status == "error"
    assert "5000000" in refused.content_markdown
    assert not ws.sources
    assert ws.used == 0
    archive.assert_not_awaited()


@pytest.mark.parametrize(("rows", "archive_lookups"), [(10, 1), (1000, 0)])
async def test_a_stalled_download_tries_the_archive_only_when_another_copy_could_be_read(
    base_url: str,
    tmp_path: Path,
    archive: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    archive_lookups: int,
) -> None:
    monkeypatch.setattr(workspace, "DOCUMENT_TEXT_PDF_MAX_BYTES", 1000)

    async with _question_workspace(tmp_path) as ws:
        failed = await tools.fetch(f"{base_url}stalled.csv?rows={rows}", ctx=tools.question_ladder_context())

    assert failed.status == "error"
    assert archive.await_count == archive_lookups
    assert not ws.sources
    assert ws.used == 0
    if not archive_lookups:
        assert str(len(b"2026,7\n") * rows) in failed.content_markdown


async def test_a_page_request_without_a_workspace_file_keeps_the_short_limit(base_url: str) -> None:
    """Archive snapshots, derived feeds and robots.txt are never saved, so none may take the longer time."""
    ctx = replace(tools.question_ladder_context(), policy=GAP_FILL_FETCH_POLICY, retain_source=False)
    async with guard._get_session() as session:
        result = await direct_fetch._fetch_direct(session, f"{base_url}steady.csv", {}, ctx)

    assert result.failure_class == "timeout"
