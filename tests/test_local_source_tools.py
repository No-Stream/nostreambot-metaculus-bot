"""Public fetch/read_document behavior over parsed local sources."""

from __future__ import annotations

import asyncio
import io
import threading
import zipfile
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest

from metaculus_bot.research.agentic import ladder_adapter
from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.dispatch import format_tool_content
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.document_text import DocumentDigest
from metaculus_bot.research.fetch_ladder import guard, run_cache, rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext, LocalReadReceipt
from metaculus_bot.research.source_documents import ParsedSource, SourceMember, SourceSection
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.resolution_source_fakes import FakeResponse, FakeSession

_URL = "https://example.com/results.zip"


def _archive() -> ParsedSource:
    return ParsedSource(
        kind="archive",
        sections=(
            SourceSection("notes.txt", None, "Background only."),
            SourceSection(
                "results.xlsx", "Summary", "Sheet: Summary\nrow 1: A1=month | B1=value\nrow 2: A2=May | B2=42"
            ),
            SourceSection("results.xlsx", "Details", "Sheet: Details\nrow 1: A1=June | B1=47"),
        ),
        members=(
            SourceMember("notes.txt", 16, True, kind="text"),
            SourceMember("results.xlsx", 500, True, kind="workbook"),
            SourceMember("scan.bin", 20, False, reason="unsupported archive member type"),
        ),
    )


def _plain(*, local_file: str | None = None) -> PlainFetchResult:
    return PlainFetchResult(
        "ok",
        ladder_adapter.LOCAL_NAVIGATION_METHOD,
        "inventory from ladder",
        [],
        _URL,
        content_type="application/zip",
        local_kind="archive",
        navigation_only=True,
        local_file=local_file,
    )


@pytest.mark.asyncio
async def test_fetch_archive_navigates_then_reads_exact_member_and_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _archive()
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", AsyncMock(return_value=_plain()))
    monkeypatch.setattr(agentic_tools.run_cache, "local_source_for", lambda _url: source)

    inventory = await agentic_tools.fetch(_URL)
    member_inventory = await agentic_tools.fetch(_URL, member="results.xlsx")
    selected = await agentic_tools.fetch(_URL, member="results.xlsx", sheet="Summary")

    assert inventory.method == ladder_adapter.LOCAL_NAVIGATION_METHOD
    assert "results.xlsx" in inventory.content_markdown
    assert "B2=42" not in inventory.content_markdown
    assert member_inventory.method == ladder_adapter.LOCAL_NAVIGATION_METHOD
    assert "Sheet: Summary" in member_inventory.content_markdown
    assert "B2=42" not in member_inventory.content_markdown
    assert selected.method == ladder_adapter.LOCAL_SOURCE_METHOD
    assert "[Member: results.xlsx | Sheet: Summary]" in selected.content_markdown
    assert "B2=42" in selected.content_markdown


@pytest.mark.asyncio
async def test_fetch_local_selection_errors_are_typed_and_never_reenter_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch_via_ladder = AsyncMock(return_value=_plain())
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", fetch_via_ladder)
    monkeypatch.setattr(agentic_tools.run_cache, "local_source_for", lambda _url: _archive())

    outcome = await agentic_tools.fetch(_URL, sheet="Summary")

    assert outcome.status == "error"
    assert outcome.method == "local_selection"
    assert "Select an archive member" in outcome.content_markdown
    fetch_via_ladder.assert_awaited_once()


@pytest.mark.asyncio
async def test_read_document_queries_all_local_sections_without_paid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agentic_tools,
        "_acquire_local_document",
        AsyncMock(return_value=agentic_tools.local_document.HeldDocument(source=_archive())),
    )
    paid_reader = AsyncMock(side_effect=AssertionError("parsed local source must never use the paid reader"))
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_reader)

    outcome = await agentic_tools.read_document(_URL, "June value")

    assert outcome.status == "ok"
    assert outcome.method == agentic_tools.local_document.DIGEST_LOCAL_METHOD
    assert "Searched 3 readable sections" in outcome.content_markdown
    assert "June" in outcome.content_markdown
    paid_reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_read_document_local_refusal_never_uses_paid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    refusal = replace(
        _plain(),
        status="error",
        method="plain",
        text="Local archive read refused: expanded size limit exceeded.",
        local_read_refused=True,
        navigation_only=False,
    )
    monkeypatch.setattr(
        agentic_tools,
        "_acquire_local_document",
        AsyncMock(return_value=agentic_tools.local_document.HeldDocument(local_refusal=refusal)),
    )
    paid_reader = AsyncMock(side_effect=AssertionError("typed local refusal must be terminal"))
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_reader)

    outcome = await agentic_tools.read_document(_URL, "value")

    assert outcome.status == "error"
    assert outcome.method == "plain"
    assert "expanded size limit" in outcome.content_markdown
    paid_reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_local_digest_timeout_is_terminal_and_never_uses_paid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def slow_digest(*args: object, **kwargs: object) -> DocumentDigest:
        del args, kwargs
        release.wait(timeout=1)
        return DocumentDigest(block="late digest", passages=1)

    paid_reader = MagicMock(side_effect=AssertionError("timed-out local digest must never use the paid reader"))
    monkeypatch.setattr(
        agentic_tools,
        "_acquire_local_document",
        AsyncMock(return_value=agentic_tools.local_document.HeldDocument(source=_archive())),
    )
    monkeypatch.setattr(agentic_tools.source_presentation, "digest_source", slow_digest)
    monkeypatch.setattr(agentic_tools, "pdf_parse_semaphore", lambda: asyncio.Semaphore(1))
    monkeypatch.setattr(agentic_tools, "_READ_DOCUMENT_TOTAL_BUDGET_S", 0.01)
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_reader)

    outcome = await agentic_tools.read_document(_URL, "value")
    release.set()

    assert outcome.status == "error"
    assert outcome.method == "local_selection"
    assert "timed out" in outcome.content_markdown
    paid_reader.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_local_digest_holds_worker_capacity_until_thread_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    guard = threading.Lock()
    running = 0
    peak_running = 0

    def slow_digest(*args: object, **kwargs: object) -> DocumentDigest:
        del args, kwargs
        nonlocal running, peak_running
        with guard:
            running += 1
            peak_running = max(peak_running, running)
        started.set()
        release.wait(timeout=2)
        with guard:
            running -= 1
        return DocumentDigest(block="digest", passages=1)

    gate = asyncio.Semaphore(1)
    monkeypatch.setattr(agentic_tools.source_presentation, "digest_source", slow_digest)
    monkeypatch.setattr(agentic_tools, "pdf_parse_semaphore", lambda: gate)

    cancelled = asyncio.create_task(
        agentic_tools._local_source_digest_outcome(
            _URL,
            "value",
            _archive(),
            member=None,
            sheet=None,
            budget_seconds=1,
        )
    )
    await asyncio.to_thread(started.wait, 1)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    queued = asyncio.create_task(
        agentic_tools._local_source_digest_outcome(
            _URL,
            "value",
            _archive(),
            member=None,
            sheet=None,
            budget_seconds=1,
        )
    )
    await asyncio.sleep(0.05)
    assert peak_running == 1
    release.set()
    outcome = await queued

    assert outcome.status == "ok"
    assert peak_running == 1


@pytest.mark.asyncio
async def test_outer_acquisition_wall_still_hands_generic_timeout_to_paid_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_ordinary_read(
        _url: str,
        *,
        ctx: LadderContext | None,
        local_read_receipt: LocalReadReceipt,
    ) -> agentic_tools.local_document.HeldDocument:
        del ctx, local_read_receipt
        await asyncio.sleep(10)
        raise AssertionError("outer wall did not cancel ordinary local acquisition")

    paid_reader = MagicMock(return_value=("Paid reader answer.", 1, ["SUCCESS"]))
    monkeypatch.setattr(agentic_tools, "_run_local_document_ladder", slow_ordinary_read)
    monkeypatch.setattr(agentic_tools, "_LOCAL_DOCUMENT_BUDGET_S", 0.01)
    monkeypatch.setattr(agentic_tools, "_url_context_robots_skip", AsyncMock(return_value=False))
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_reader)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    outcome = await asyncio.wait_for(agentic_tools.read_document(_URL, "value"), timeout=1)

    assert outcome.status == "ok"
    assert outcome.method == "document"
    assert outcome.content_markdown == "Paid reader answer."
    paid_reader.assert_called_once()


@pytest.mark.asyncio
async def test_outer_wall_after_local_bytes_is_terminal_and_never_pays(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_local_parse(
        _url: str,
        *,
        ctx: LadderContext | None,
        local_read_receipt: LocalReadReceipt,
    ) -> agentic_tools.local_document.HeldDocument:
        del ctx
        local_read_receipt.encountered = True
        await asyncio.sleep(10)
        raise AssertionError("outer wall did not cancel local parsing wait")

    paid_reader = MagicMock(side_effect=AssertionError("timed-out local source must never use the paid reader"))
    monkeypatch.setattr(agentic_tools, "_run_local_document_ladder", slow_local_parse)
    monkeypatch.setattr(agentic_tools, "_LOCAL_DOCUMENT_BUDGET_S", 0.01)
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid_reader)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    outcome = await asyncio.wait_for(agentic_tools.read_document(_URL, "value"), timeout=1)

    assert outcome.status == "error"
    assert outcome.method == "local_selection"
    assert "bytes were acquired" in outcome.content_markdown
    paid_reader.assert_not_called()


@pytest.mark.asyncio
async def test_outer_wall_detects_local_source_cached_during_acquisition(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_cache_presentation(
        _url: str,
        *,
        ctx: LadderContext | None,
        local_read_receipt: LocalReadReceipt,
    ) -> agentic_tools.local_document.HeldDocument:
        del ctx, local_read_receipt
        await asyncio.sleep(10)
        raise AssertionError("outer wall did not cancel cached source presentation")

    cache_reads = iter((None, _archive()))
    monkeypatch.setattr(agentic_tools.run_cache, "local_source_for", lambda _url: next(cache_reads))
    monkeypatch.setattr(agentic_tools, "_run_local_document_ladder", slow_cache_presentation)
    monkeypatch.setattr(agentic_tools, "_LOCAL_DOCUMENT_BUDGET_S", 0.01)

    held = await asyncio.wait_for(agentic_tools._acquire_local_document(_URL), timeout=1)

    assert held.local_refusal is not None
    assert held.local_refusal.local_read_refused is True


def test_fetch_continuations_fit_final_dispatch_budget_without_losing_text() -> None:
    text = "x" * 17_000
    links = ["https://example.com/" + "a" * 200, "https://example.com/" + "b" * 200]
    starts = [0]
    reconstructed = ""

    while starts:
        start = starts.pop()
        outcome = agentic_tools._render_fetch_outcome(_URL, text, links, method="plain", start_char=start)
        dispatched = format_tool_content("fetch", outcome, 8_000)
        assert len(dispatched) <= 8_000
        marker_start = outcome.content_markdown.find("\n[truncated at ")
        body = outcome.content_markdown if marker_start < 0 else outcome.content_markdown[:marker_start]
        reconstructed += body
        if outcome.truncated:
            marker = outcome.content_markdown[marker_start:]
            starts.append(int(marker.split("start_char=", 1)[1].split("]", 1)[0]))

    assert reconstructed == text


@pytest.mark.asyncio
async def test_long_archive_inventory_paginates_to_late_exact_member(monkeypatch: pytest.MonkeyPatch) -> None:
    members = tuple(
        SourceMember(f"nested/{index:03d}-" + "long-name-" * 10 + ".txt", 10, True, kind="text") for index in range(128)
    )
    late_member = members[-1].name
    source = ParsedSource(
        kind="archive",
        sections=tuple(SourceSection(member.name, None, f"content for {member.name}") for member in members),
        members=members,
    )
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", AsyncMock(return_value=_plain()))
    monkeypatch.setattr(agentic_tools.run_cache, "local_source_for", lambda _url: source)

    first = await agentic_tools.fetch(_URL)
    pages = [first]
    while pages[-1].truncated:
        continuation_start = int(pages[-1].content_markdown.split("start_char=", 1)[1].split("]", 1)[0])
        pages.append(await agentic_tools.fetch(_URL, start_char=continuation_start))
    selected = await agentic_tools.fetch(_URL, member=late_member)

    assert first.truncated is True
    assert late_member not in first.content_markdown
    assert late_member in pages[-1].content_markdown
    assert selected.method == ladder_adapter.LOCAL_SOURCE_METHOD
    assert f"content for {late_member}" in selected.content_markdown


def test_public_source_tool_schemas_advertise_exact_selectors() -> None:
    by_name = {tool.name: tool.parameters for tool in agentic_tools.build_gap_fill_tools("topic")}

    assert set(by_name["fetch"]["properties"]) == {"url", "start_char", "member", "sheet"}
    assert set(by_name["read_document"]["properties"]) == {"url", "ask", "member", "sheet"}
    assert by_name["fetch"]["required"] == ["url"]
    assert by_name["read_document"]["required"] == ["url", "ask"]
    image_schema = by_name["view_image"]["properties"]["images"]["items"]
    assert by_name["view_image"]["required"] == ["images"]
    assert image_schema["required"] == ["url"]


def test_formatter_caps_large_link_metadata_even_when_body_is_empty() -> None:
    outcome = ToolOutcome(
        content_markdown="",
        method="plain",
        links=[f"https://example.com/{index}/" + "x" * 1_000 for index in range(25)],
    )

    assert len(format_tool_content("fetch", outcome, 8_000)) <= 8_000


@pytest.mark.asyncio
async def test_saved_text_reopens_without_network_or_paid_reader(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = PythonWorkspace(tmp_path)
    url = "https://example.com/data.csv"
    name = ws.save(url, b"item,count\napples,10\n", "text/csv")
    token = workspace.set(ws)
    network = AsyncMock(side_effect=AssertionError("saved bytes should be used"))
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", network)
    try:
        result = await agentic_tools.fetch(url)
        answer = await agentic_tools.read_document(url, "apples count")
    finally:
        workspace.reset(token)
    assert "apples,10" in result.content_markdown
    assert "apples,10" in answer.content_markdown
    assert result.local_file == name
    assert answer.local_file == name
    network.assert_not_awaited()


@pytest.mark.asyncio
async def test_workspace_timeout_waiting_for_parse_slot_starts_no_worker(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = PythonWorkspace(tmp_path)
    url = "https://example.com/data.csv"
    ws.save(url, b"value\n10\n", "text/csv")
    token = workspace.set(ws)
    gate = asyncio.Semaphore(0)
    monkeypatch.setattr(agentic_tools, "pdf_parse_semaphore", lambda: gate)
    try:
        result = await agentic_tools._workspace_outcome(
            url, None, None, ask="value", deadline=agentic_tools.monotonic()
        )
    finally:
        workspace.reset(token)
    assert result is not None
    assert result.status == "error"
    assert gate.locked()


@pytest.mark.asyncio
async def test_workspace_preview_timeout_keeps_slot_until_worker_finishes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = PythonWorkspace(tmp_path)
    url = "https://example.com/data.csv"
    ws.save(url, b"value\n10\n", "text/csv")
    token = workspace.set(ws)
    gate = asyncio.Semaphore(1)
    started = threading.Event()
    finish = threading.Event()
    original = agentic_tools.local_source_kind

    def slow_preview(path, content_type):
        started.set()
        finish.wait(5)
        return original(path, content_type)

    monkeypatch.setattr(agentic_tools, "pdf_parse_semaphore", lambda: gate)
    monkeypatch.setattr(agentic_tools, "local_source_kind", slow_preview)
    try:
        result = await agentic_tools._workspace_outcome(
            url, None, None, ask="value", deadline=agentic_tools.monotonic() + 0.1
        )
        assert started.is_set()
        assert result is not None
        assert result.status == "error"
        assert gate.locked()
        finish.set()
        await asyncio.wait_for(gate.acquire(), timeout=2)
        gate.release()
        second = await agentic_tools._workspace_outcome(
            url, None, None, ask="value", deadline=agentic_tools.monotonic() + 2
        )
        assert second is not None
        assert second.status == "ok"
    finally:
        finish.set()
        workspace.reset(token)


@pytest.mark.asyncio
async def test_saved_html_is_classified_without_request(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = PythonWorkspace(tmp_path)
    url = "https://example.com/article"
    name = ws.save(
        url,
        b"<html><body><article><p>Apple production reached 123 tonnes in 2025.</p></article></body></html>",
        "text/html",
    )
    token = workspace.set(ws)
    network = AsyncMock(side_effect=AssertionError("saved HTML must not be fetched again"))
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", network)
    try:
        result = await agentic_tools.fetch(url)
        answer = await agentic_tools.read_document(url, "apple production")
    finally:
        workspace.reset(token)
    assert "123" in result.content_markdown
    assert "123" in answer.content_markdown
    assert result.local_file == name
    assert answer.local_file == name
    network.assert_not_awaited()


@pytest.mark.asyncio
async def test_evicted_csv_reopens_from_workspace_through_public_handlers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_cache.clear()
    monkeypatch.setattr(run_cache, "_MAX_ENTRIES", 1)
    monkeypatch.setattr(rungs, "render_page", AsyncMock(return_value=None))
    monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
    url = "https://example.com/data.csv"
    other = "https://example.com/other.csv"
    session = FakeSession(
        {
            url: FakeResponse(200, body=b"item,count\napples,10\n", content_type="text/csv"),
            other: FakeResponse(200, body=b"item,count\npears,99\n", content_type="text/csv"),
        }
    )
    ctx = agentic_tools.question_ladder_context(session=session)
    initial_attempts = ctx.shared.url_context_attempts_left
    paid = MagicMock(side_effect=AssertionError("downloaded data must not spend a paid read"))
    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", paid)
    handlers = {tool.name: tool.handler for tool in agentic_tools.build_gap_fill_tools("fruit", ctx=ctx)}
    ws = PythonWorkspace(tmp_path)
    token = workspace.set(ws)
    try:
        first = await handlers["fetch"](url=url)
        await handlers["fetch"](url=other)
        assert run_cache.source_read_for(url) is None
        reopened = await handlers["fetch"](url=url)
        answer = await handlers["read_document"](url=url, ask="apples count")
        assert "apples,10" in reopened.content_markdown
        assert "apples,10" in answer.content_markdown
        assert reopened.local_file == first.local_file
        assert answer.local_file == first.local_file
        assert session.requested == [url, other]
        assert ctx.shared.url_context_attempts_left == initial_attempts
        paid.assert_not_called()
    finally:
        workspace.reset(token)
        run_cache.clear()


@pytest.mark.asyncio
async def test_fetch_uses_result_file_when_same_url_has_newer_revision(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://example.com/data.zip"
    ws = PythonWorkspace(tmp_path)

    def archive(value: int) -> bytes:
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as zipped:
            zipped.writestr("data.csv", f"value\n{value}\n")
        return output.getvalue()

    async def acquire(*args, **kwargs):
        first = ws.save(url, archive(10), "application/zip")
        ws.save(url, archive(99), "application/zip")
        return PlainFetchResult("ok", "local_navigation", "", [], url, local_kind="archive", local_file=first)

    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", acquire)
    token = workspace.set(ws)
    try:
        outcome = await agentic_tools.fetch(url, member="data.csv")
    finally:
        workspace.reset(token)
    assert "10" in outcome.content_markdown
    assert "99" not in outcome.content_markdown
    assert outcome.local_file != ws.latest[url]


@pytest.mark.asyncio
async def test_cancelled_preview_releases_slot_only_after_worker_finishes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = PythonWorkspace(tmp_path)
    url = "https://example.com/data.csv"
    ws.save(url, b"value\n10\n", "text/csv")
    token = workspace.set(ws)
    gate = asyncio.Semaphore(1)
    started = threading.Event()
    finish = threading.Event()
    original = agentic_tools.local_source_kind

    def slow_preview(path, content_type):
        started.set()
        finish.wait(5)
        return original(path, content_type)

    monkeypatch.setattr(agentic_tools, "pdf_parse_semaphore", lambda: gate)
    monkeypatch.setattr(agentic_tools, "local_source_kind", slow_preview)
    try:
        task = asyncio.create_task(
            agentic_tools._workspace_outcome(url, None, None, deadline=agentic_tools.monotonic() + 5)
        )
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.locked()
        finish.set()
        await asyncio.wait_for(gate.acquire(), timeout=2)
        gate.release()
    finally:
        finish.set()
        workspace.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed", [5, 10, 11])
async def test_download_and_preview_share_digest_deadline(tmp_path, monkeypatch, elapsed):
    ws = PythonWorkspace(tmp_path)
    now = 0
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("data.csv", "name,count\napples,10")

    def preview(path, member):
        nonlocal now
        now += 1
        return _archive()

    async def acquire(*args, **kwargs):
        nonlocal now
        now += elapsed
        return _plain(local_file=ws.save(_URL, output.getvalue(), "application/zip"))

    digest = AsyncMock(return_value=ToolOutcome(content_markdown="42"))
    paid = AsyncMock(side_effect=AssertionError("local bytes available"))
    monkeypatch.setattr(agentic_tools, "_READ_DOCUMENT_TOTAL_BUDGET_S", 11)
    monkeypatch.setattr(agentic_tools, "monotonic", lambda: now)
    monkeypatch.setattr(agentic_tools, "archive_preview", preview)
    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", acquire)
    monkeypatch.setattr(agentic_tools, "_local_source_digest_outcome", digest)
    monkeypatch.setattr(agentic_tools, "_remote_document", paid)
    token = workspace.set(ws)
    try:
        result = await agentic_tools.read_document(_URL, "value", member="results.xlsx", sheet="Summary")
    finally:
        workspace.reset(token)
    if elapsed == 5:
        assert result.status == "ok"
        assert digest.await_args is not None
        assert digest.await_args.kwargs["budget_seconds"] == 5
    else:
        assert result.status == "error"
        digest.assert_not_awaited()
        assert now == 11
    paid.assert_not_awaited()


@pytest.mark.asyncio
async def test_remote_read_cannot_claim_a_concurrent_download(tmp_path, monkeypatch):
    ws = PythonWorkspace(tmp_path)
    ctx = agentic_tools.question_ladder_context()
    url = "https://example.com/report"
    handlers = {tool.name: tool.handler for tool in agentic_tools.build_gap_fill_tools("data", ctx=ctx)}
    monkeypatch.setenv(agentic_tools.GOOGLE_API_KEY_ENV, "offline")
    monkeypatch.setattr(
        agentic_tools, "_acquire_local_document", AsyncMock(return_value=agentic_tools.local_document.HeldDocument())
    )
    monkeypatch.setattr(agentic_tools, "_url_context_robots_skip", AsyncMock(return_value=False))

    def reader(url, ask):
        ws.save(url, b"value,10", "text/csv")
        return "value,99", 1, []

    monkeypatch.setattr(agentic_tools, "_run_document_read_sync", reader)
    token = workspace.set(ws)
    try:
        remote = await handlers["read_document"](url=url, ask="value")
        local = await handlers["fetch"](url=url)
    finally:
        workspace.reset(token)
    assert remote.status == "ok"
    assert remote.content_markdown == "value,99"
    assert remote.local_file not in ws.sources
    assert ws.latest[url] not in format_tool_content("read_document", remote, ws.max_result_chars)
    assert local.local_file == ws.latest[url]
    assert local.content_markdown.strip() == "value,10"
