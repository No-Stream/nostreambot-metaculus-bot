"""Rendered HTML wins over a retained thin direct response on every later tool read."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from metaculus_bot.research import rendered_fetch
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.fetch_ladder import classify, guard, ladder, run_cache, rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.ladder import fetch_url
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_FETCH_POLICY
from metaculus_bot.research.fetch_ladder.verdict import PageExtraction
from metaculus_bot.research.rendered_fetch import RenderedPage
from metaculus_bot.research.resolution_fetch_result import FetchResult
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.resolution_source_fakes import FakeResponse, FakeSession

_URL = "https://example.com/brief"
_FINAL_URL = "https://example.com/article"
_RENDERED_URL = "https://example.com/article/current"
_DIRECT_HTML = "<!doctype html><html><body>DIRECT_SOURCE</body></html>"
_RENDERED_HTML = "<!doctype html><html><body>RENDERED_SOURCE</body></html>"
_CONCURRENT_HTML = "<!doctype html><html><body>CONCURRENT_SOURCE</body></html>"
_EMPTY_RENDER_HTML = "<!doctype html><html><body>EMPTY_RENDER</body></html>"
_DIRECT_TEXT = "d" * 41
_LATE_FACT = "The recovered report records 18,000 admissions in the revised table."
_RENDERED_TEXT = "p" * 8_000 + _LATE_FACT + "s" * (18_000 - 8_000 - len(_LATE_FACT))


def _rendered_session(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeSession, LadderContext]:
    monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
    monkeypatch.setattr(rungs, "RESOLUTION_SOURCE_RENDER_MIN_BUDGET_S", 0.01)

    def extract_page_text(
        _html_text: str,
        body: bytes,
        _url: str,
        _undecodable_ratio: float,
        *,
        remaining_wall_s: float | None = None,
    ) -> PageExtraction:
        del remaining_wall_s
        if b"EMPTY_RENDER" in body:
            return PageExtraction(text=None)
        return PageExtraction(text=_RENDERED_TEXT if b"RENDERED_SOURCE" in body else _DIRECT_TEXT)

    async def render_page(url: str, **_kwargs: object) -> RenderedPage:
        return RenderedPage(url=url, content_type="text/html", html=_RENDERED_HTML, final_url=_RENDERED_URL)

    monkeypatch.setattr(classify, "_extract_page_text", extract_page_text)
    monkeypatch.setattr(rungs, "render_page", render_page)
    session = FakeSession(
        {
            _URL: FakeResponse(302, headers={"Location": _FINAL_URL}),
            _FINAL_URL: FakeResponse(200, body=_DIRECT_HTML.encode(), content_type="text/html"),
        }
    )
    return session, agentic_tools.question_ladder_context(session=session)


@pytest.mark.asyncio
async def test_rendered_page_wins_for_continuations_on_both_redirect_aliases(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ctx = _rendered_session(monkeypatch)
    ws = PythonWorkspace(tmp_path)
    workspace_token = workspace.set(ws)
    try:
        first = await agentic_tools.fetch(_URL, ctx=ctx)
        original_file = next(name for name, source_url in ws.sources.items() if source_url == _FINAL_URL)

        requested_alias_page = await agentic_tools.fetch(_URL, start_char=7_000, ctx=ctx)
        landed_alias_page = await agentic_tools.fetch(_FINAL_URL, start_char=7_000, ctx=ctx)
        rendered_alias_page = await agentic_tools.fetch(_RENDERED_URL, start_char=7_000, ctx=ctx)

        assert first.truncated is True
        assert first.method == "rendered"
        assert _LATE_FACT in requested_alias_page.content_markdown
        assert _LATE_FACT in landed_alias_page.content_markdown
        assert _LATE_FACT in rendered_alias_page.content_markdown
        assert ws.sources[original_file] == _FINAL_URL
        assert (ws.cwd / original_file).read_bytes() == _DIRECT_HTML.encode()
        assert session.requested == [_URL, _FINAL_URL]
    finally:
        workspace.reset(workspace_token)


@pytest.mark.asyncio
async def test_read_document_uses_rendered_page_after_thin_html_was_retained(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ctx = _rendered_session(monkeypatch)
    ws = PythonWorkspace(tmp_path)
    workspace_token = workspace.set(ws)
    paid_read = MagicMock(side_effect=AssertionError("a cached rendered page must stay on the free path"))
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_read)
    try:
        first = await agentic_tools.fetch(_URL, ctx=ctx)

        document = await agentic_tools.read_document(_FINAL_URL, "18,000 admissions", ctx=ctx)

        assert first.truncated is True
        assert document.status == "ok"
        assert _LATE_FACT in document.content_markdown
        paid_read.assert_not_called()
        assert session.requested == [_URL, _FINAL_URL]
    finally:
        workspace.reset(workspace_token)


@pytest.mark.asyncio
async def test_rendered_cleanup_preserves_a_newer_workspace_download(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _session, ctx = _rendered_session(monkeypatch)
    ws = PythonWorkspace(tmp_path)
    workspace_token = workspace.set(ws)
    render_page = rungs.render_page
    concurrent_files: list[str] = []

    async def save_concurrent_download(url: str, **kwargs: Any) -> RenderedPage | None:
        del url
        concurrent_file = ws.save(_FINAL_URL, _CONCURRENT_HTML.encode(), "text/html")
        assert concurrent_file is not None
        concurrent_files.append(concurrent_file)
        return await render_page(_FINAL_URL, **kwargs)

    monkeypatch.setattr(rungs, "render_page", save_concurrent_download)
    try:
        await agentic_tools.fetch(_URL, ctx=ctx)

        assert ws.latest[_FINAL_URL] == concurrent_files[0]
        assert (ws.cwd / concurrent_files[0]).read_bytes() == _CONCURRENT_HTML.encode()
    finally:
        workspace.reset(workspace_token)


@pytest.mark.asyncio
async def test_js_wall_successful_replacement_still_clears_its_saved_aliases(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = PythonWorkspace(tmp_path)
    workspace_token = workspace.set(ws)
    direct_file = ws.save(_FINAL_URL, _DIRECT_HTML.encode(), "text/html")
    assert direct_file is not None
    for alias in (_URL, _FINAL_URL, _RENDERED_URL):
        ws.latest[alias] = direct_file
    direct = FetchResult(
        url=_FINAL_URL,
        status="js_wall",
        text="",
        http_status=200,
        content_type="text/html",
        local_file=direct_file,
    )
    replacement = FetchResult(
        url=_RENDERED_URL,
        status="success",
        text="rescued text",
        http_status=200,
        content_type="text/html",
        route="wayback",
    )

    async def direct_fetch(*_args: object) -> FetchResult:
        return direct

    async def rescue(*_args: object, **_kwargs: object) -> FetchResult:
        return replacement

    monkeypatch.setattr(ladder.direct_fetch, "_fetch_direct", direct_fetch)
    monkeypatch.setattr(ladder, "_escalate_unresolved", rescue)
    try:
        result = await ladder._fetch_one(None, _URL, {}, ctx=LadderContext())

        assert result.status == "success"
        assert result.route == "wayback"
        assert all(alias not in ws.latest for alias in (_URL, _FINAL_URL, _RENDERED_URL))
        assert (ws.cwd / direct_file).read_bytes() == _DIRECT_HTML.encode()
    finally:
        workspace.reset(workspace_token)


@pytest.mark.asyncio
async def test_cached_thin_redirect_keeps_all_aliases_after_rendered_upgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    session, ctx = _rendered_session(monkeypatch)
    no_render_policy = replace(
        GAP_FILL_FETCH_POLICY,
        rungs_enabled=frozenset(),
        thin_content_escalation_chars=None,
    )

    direct = await fetch_url(_URL, policy=no_render_policy, ctx=ctx)
    assert run_cache.aliases_for(_FINAL_URL) == frozenset({_URL, _FINAL_URL})
    rendered = await fetch_url(_FINAL_URL, policy=GAP_FILL_FETCH_POLICY, ctx=ctx)
    requested_alias = await fetch_url(_URL, policy=GAP_FILL_FETCH_POLICY, ctx=ctx)
    landed_alias = await fetch_url(_FINAL_URL, policy=GAP_FILL_FETCH_POLICY, ctx=ctx)
    rendered_alias = await fetch_url(_RENDERED_URL, policy=GAP_FILL_FETCH_POLICY, ctx=ctx)

    assert direct.status == "success"
    assert len(direct.text) == 41
    assert rendered.route == "rendered"
    assert _LATE_FACT in rendered.text
    assert all(result.route == "rendered" for result in (requested_alias, landed_alias, rendered_alias))
    assert all(result.cache_hit for result in (requested_alias, landed_alias, rendered_alias))
    assert session.requested == [_URL, _FINAL_URL]


@pytest.mark.asyncio
async def test_unsuccessful_render_keeps_the_cached_thin_page_and_workspace_file(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ctx = _rendered_session(monkeypatch)
    ws = PythonWorkspace(tmp_path)
    workspace_token = workspace.set(ws)

    async def render_empty(url: str, **_kwargs: object) -> RenderedPage:
        return RenderedPage(url=url, content_type="text/html", html=_EMPTY_RENDER_HTML)

    monkeypatch.setattr(rungs, "render_page", render_empty)
    no_render_policy = replace(
        GAP_FILL_FETCH_POLICY,
        rungs_enabled=frozenset(),
        thin_content_escalation_chars=None,
    )
    try:
        direct = await fetch_url(_URL, policy=no_render_policy, ctx=ctx)
        direct_file = direct.local_file
        assert direct_file is not None

        result = await fetch_url(_FINAL_URL, policy=GAP_FILL_FETCH_POLICY, ctx=ctx)

        assert result.status == "success"
        assert result.route == "rendered"
        assert result.text == _DIRECT_TEXT
        assert ws.latest[_URL] == direct_file
        assert ws.latest[_FINAL_URL] == direct_file
        assert run_cache.aliases_for(_FINAL_URL) == frozenset({_URL, _FINAL_URL})
        assert (ws.cwd / direct_file).read_bytes() == _DIRECT_HTML.encode()
        assert session.requested == [_URL, _FINAL_URL]
    finally:
        workspace.reset(workspace_token)
        rendered_fetch.reset_render_state()
