"""Archived captures standing in for sources whose own host failed, read the way production reads them.

Each test drives the real tools over a fake HTTP session: the live URL is gone, the Wayback Machine
redirects to a dated capture, and everything after that is the production ladder, cache and parser.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from openpyxl import Workbook
from PIL import Image

from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import LoopResult
from metaculus_bot.research.fetch_ladder import guard, run_cache
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.ladder import fetch_url
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_DOCUMENT_POLICY, RESOLUTION_SOURCE_POLICY
from metaculus_bot.research.wayback import wayback_snapshot_url
from tests.agentic_fakes import FakeLlm, loop_config, prior_call, response, tool_call
from tests.resolution_source_fakes import FakeResponse, FakeSession, _snapshot_url
from tests.test_document_text import build_text_pdf

_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
# Pinned in a past year, so a read that consults its own clock states a different age.
_NOW = datetime(2025, 9, 4, tzinfo=UTC)
_CAPTURED = _NOW - timedelta(days=6)
_LEAD = f"[Archived copy from the Wayback Machine, captured {_CAPTURED.date().isoformat()}, 6 days before"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
    run_cache.clear()
    yield
    run_cache.clear()


def _archive_only_session(captures: dict[str, tuple[bytes, str]]) -> FakeSession:
    """Every URL in ``captures`` is a 404 on its own host and a dated capture in the archive."""
    handlers: dict[str, Any] = {}
    for url, (body, content_type) in captures.items():
        captured_url = _snapshot_url(url, captured=_CAPTURED)
        handlers[wayback_snapshot_url(url, now=_NOW)] = FakeResponse(302, headers={"Location": captured_url})
        handlers[captured_url] = FakeResponse(200, body=body, content_type=content_type)
        handlers[url] = FakeResponse(404)
    return FakeSession(handlers)


def _workbook(admissions: int) -> bytes:
    book = Workbook()
    notes = book.active
    assert notes is not None
    notes.title = "Notes"
    notes["A1"] = "Methodology only"
    data = book.create_sheet("Weekly")
    data.append(["Week", "Admissions"])
    data.append(["2025-W35", admissions])
    stream = io.BytesIO()
    book.save(stream)
    return stream.getvalue()


def _png() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (640, 480), color="navy").save(stream, format="PNG")
    return stream.getvalue()


async def _research(
    session: FakeSession, calls: list[tuple[str, dict[str, Any]]], *, cited: list[str] | None = None
) -> tuple[LoopResult, dict[str, str], str]:
    """Run the research loop through ``calls`` and return it, each call's reply, and the opening brief."""
    llm = FakeLlm(
        [
            response(tool_calls=[prior_call()]),
            *(response(tool_calls=[tool_call(f"call{i}", name, args)]) for i, (name, args) in enumerate(calls)),
            response("Report"),
        ]
    )
    result = await run_agentic_loop(
        "system",
        "brief",
        agentic_tools.build_gap_fill_tools(
            "weekly admissions", ctx=replace(agentic_tools.question_ladder_context(session=session), now=_NOW)
        ),
        loop_config(max_steps=len(calls) + 3, wall_deadline_s=20.0),
        llm_call=llm,
        resolution_source_urls=cited,
    )
    replies = {
        message["tool_call_id"]: message["content"] for message in result.transcript if message.get("role") == "tool"
    }
    return result, replies, str(llm.calls[0]["messages"][1]["content"])


@pytest.mark.asyncio
async def test_an_archived_workbook_can_be_browsed_by_sheet_and_reopened() -> None:
    listed, direct = "https://health.example.gov/weekly.xlsx", "https://health.example.gov/regional.xlsx"
    session = _archive_only_session({listed: (_workbook(947), _XLSX), direct: (_workbook(312), _XLSX)})

    result, replies, _ = await _research(
        session,
        [
            ("fetch", {"url": listed}),
            ("fetch", {"url": listed, "sheet": "Weekly"}),
            ("read_document", {"url": listed, "ask": "Admissions 2025-W35", "sheet": "Weekly"}),
            ("fetch", {"url": direct, "sheet": "Weekly"}),
        ],
    )

    assert not result.telemetry.tool_errors
    assert "Notes" in replies["call0"]
    assert "Weekly" in replies["call0"]
    assert "947" in replies["call1"]
    assert "947" in replies["call2"]
    assert "312" in replies["call3"]
    for reply in replies.values():
        assert "Methodology only" not in reply
    for call_id in ("call0", "call1", "call2", "call3"):
        assert "status: ok" in replies[call_id]
        assert _LEAD in replies[call_id]
    assert session.requested.count(listed) == 1


@pytest.mark.asyncio
async def test_an_archived_page_leads_to_its_own_links_and_images(monkeypatch: pytest.MonkeyPatch) -> None:
    # No page-digest model: passages come from the local ranking it falls back to.
    monkeypatch.setattr(agentic_tools, "GAP_FILL_DOCUMENT_POLICY", replace(GAP_FILL_DOCUMENT_POLICY, digest=None))
    page, chart = "https://health.example.gov/reports/", "https://health.example.gov/img/admissions.png"
    html = (
        "<html><body><article><h1>Weekly admissions</h1><p>"
        + "Hospital admissions rose again in the latest reporting week, the agency said. " * 12
        + '</p><p><a href="/files/weekly.xlsx">Download the data</a></p>'
        '<figure><img src="/img/admissions.png" width="640" height="480">'
        "<figcaption>Weekly hospital admissions</figcaption></figure></article></body></html>"
    )
    session = _archive_only_session({page: (html.encode(), "text/html"), chart: (_png(), "image/png")})

    result, replies, _ = await _research(
        session,
        [
            ("fetch", {"url": page}),
            ("read_document", {"url": page, "ask": "admissions latest reporting week"}),
            ("view_image", {"images": [{"url": chart}]}),
        ],
    )

    assert not result.telemetry.tool_errors
    assert "- https://health.example.gov/files/weekly.xlsx" in replies["call0"]
    assert chart in replies["call0"]
    assert "Hospital admissions rose" in replies["call1"]
    assert [view.source_url for view in result.image_views] == [chart]
    for call_id in ("call0", "call1", "call2"):
        assert _LEAD in replies[call_id]


@pytest.mark.asyncio
async def test_cited_sources_served_from_the_archive_still_state_their_age_in_the_research_loop() -> None:
    """The resolution-source fetch reads the captures first, then the loop starts with their files in hand."""
    data, page = "https://health.example.gov/weekly.xlsx", "https://health.example.gov/reports/"
    html = (
        "<html><body><article><h1>Weekly admissions</h1><p>"
        + "Hospital admissions reached 947 in the latest reporting week, the agency said. " * 12
        + "</p></article></body></html>"
    )
    session = _archive_only_session({data: (_workbook(947), _XLSX), page: (html.encode(), "text/html")})
    for url in (data, page):
        cited = await fetch_url(
            url,
            policy=RESOLUTION_SOURCE_POLICY,
            ctx=LadderContext(query="Admissions 2025-W35", session=session, now=_NOW),
        )
        assert cited.text.startswith(_LEAD)

    result, replies, brief = await _research(
        session,
        [
            ("fetch", {"url": data, "sheet": "Weekly"}),
            ("read_document", {"url": data, "ask": "Admissions 2025-W35", "sheet": "Weekly"}),
            ("fetch", {"url": page}),
            ("read_document", {"url": page, "ask": "hospital admissions this week"}),
        ],
        cited=[data, page],
    )

    assert not result.telemetry.tool_errors
    capture = f"captured {_CAPTURED.date().isoformat()}"
    assert f"{data} archived copy {capture}" in brief
    for call_id, file_name in {
        "call0": "1-weekly",
        "call1": "1-weekly",
        "call2": "2-reports",
        "call3": "2-reports",
    }.items():
        assert "947" in replies[call_id]
        assert f"[Archived copy from the Wayback Machine, {capture}" in replies[call_id]
        assert f"local file: ../inputs/{file_name}" in replies[call_id]
    assert session.requested.count(data) == session.requested.count(page) == 1


@pytest.mark.asyncio
async def test_paging_an_archived_copy_never_falls_back_to_the_broken_live_file() -> None:
    url = "https://health.example.gov/report.pdf"
    report = "Hospital admissions by region.\n" * 600 + "Final total: 947 admissions."
    session = _archive_only_session({url: (report.encode(), "text/plain")})
    session._handlers[url] = [FakeResponse(200, body=b"\x00\x01garbage\xff" * 50, content_type="application/pdf")]

    _, replies, _ = await _research(session, [("fetch", {"url": url}), ("fetch", {"url": url, "start_char": 15_000})])

    assert _LEAD in replies["call0"]
    assert "Final total: 947 admissions." in replies["call1"]


@pytest.mark.asyncio
async def test_an_archived_pdf_one_question_cited_stays_labelled_for_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agentic_tools, "GAP_FILL_DOCUMENT_POLICY", replace(GAP_FILL_DOCUMENT_POLICY, digest=None))
    url = "https://health.example.gov/weekly.pdf"
    pdf = build_text_pdf([["Hospital admissions reached 947 in the latest reporting week, the agency said."]])
    session = _archive_only_session({url: (pdf, "application/pdf")})
    await fetch_url(
        url, policy=RESOLUTION_SOURCE_POLICY, ctx=LadderContext(query="admissions", session=session, now=_NOW)
    )
    ask = ("read_document", {"url": url, "ask": "hospital admissions latest reporting week"})

    _, citing, _ = await _research(session, [ask], cited=[url])
    _, later, _ = await _research(session, [ask])

    for replies in (citing, later):
        assert "947" in replies["call0"]
        assert f"[Archived copy from the Wayback Machine, captured {_CAPTURED.date().isoformat()}" in replies["call0"]


@pytest.mark.asyncio
async def test_an_archived_chart_is_read_for_every_question_that_cites_it(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://health.example.gov/img/admissions.png"
    session = _archive_only_session({url: (_png(), "image/png")})
    reader = AsyncMock(return_value="The chart shows 947 admissions.")
    monkeypatch.setattr(run_cache, "digest_image", reader)

    for question in ("Will admissions exceed 900?", "Will admissions exceed 1000?"):
        result = await fetch_url(
            url, policy=RESOLUTION_SOURCE_POLICY, ctx=LadderContext(query=question, session=session, now=_NOW)
        )
        assert result.status == "success"
        assert result.text.startswith(_LEAD)
        assert "947 admissions" in result.text

    assert session.requested.count(url) == 1
