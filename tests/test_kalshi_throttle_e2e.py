"""The Kalshi catalogue scan against a local server that rations it the way Kalshi does.

Everything from `fetch_market_snapshot` down is the production path over a real socket: the real
aiohttp session, the compressed body, the streaming parse, the single-flight share and the cache.
Only the two LLM stages are stubbed. The server's numbers are the ones measured against the live API
on 2026-12-22 (docs/constants.md "KALSHI_PAGE_SLEEP_S"): 600 tokens refilling at 200 a second, 100
charged per page, nothing charged for a refusal, rate headers on the 429s and none on the 200s.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from metaculus_bot.research import prediction_market as pmp
from metaculus_bot.research.market_retrieval import venues
from metaculus_bot.research.prediction_market import MarketSnapshot
from scripts.telemetry.markers import parse_log_text
from tests import market_retrieval_fakes as _fakes
from tests.market_retrieval_fakes import market_llm, rank_one_per_venue

reset_provider_caches = _fakes.reset_provider_caches
mock_question = _fakes.mock_question

_RAW_EVENTS = json.loads(
    (Path(__file__).parent / "data" / "kalshi_multi_close_event_2026_08_04.json").read_text(encoding="utf-8")
)["events"]


class RationedKalshi:
    """`/events` behind a token bucket that other callers at the same address also spend."""

    limit = 600.0
    refill_per_s = 200.0
    page_cost = 100.0

    def __init__(self, *, pages: int, others_per_s: float) -> None:
        self.pages = pages
        self.others_per_s = others_per_s
        self.cached_pages: set[int] = set()  # served free from the CDN, like a page someone else just asked for
        self.refusal_headers: dict[str, str] | None = None  # None sends Kalshi's own
        self.served: list[int] = []
        self.refused = 0
        self.tokens = self.limit
        self._updated = time.monotonic()

    async def events(self, request: web.Request) -> web.Response:
        now = time.monotonic()
        gained = (self.refill_per_s - self.others_per_s) * (now - self._updated)
        self.tokens = max(0.0, min(self.limit, self.tokens + gained))
        self._updated = now
        page = int(request.query.get("cursor", "0"))
        cached = page in self.cached_pages
        if not cached and self.tokens < self.page_cost:
            self.refused += 1
            remaining = int(self.tokens)
            headers = self.refusal_headers
            if headers is None:
                headers = {
                    "X-Ratelimit-Cost": f"{self.page_cost:.0f}",
                    "X-Ratelimit-Limit": f"{self.limit:.0f}",
                    "X-Ratelimit-Remaining": str(remaining),
                    "X-Ratelimit-Reset": f"{(self.limit - remaining) / self.refill_per_s:.3f}",
                }
            error = {"error": {"code": "too_many_requests", "message": "too many requests"}}
            return web.json_response(error, status=429, headers=headers)
        self.tokens -= 0.0 if cached else self.page_cost
        self.served.append(page)
        events = [{**raw, "event_ticker": f"{raw['event_ticker']}-{page}"} for raw in _RAW_EVENTS]
        cursor = str(page + 1) if page + 1 < self.pages else ""
        x_cache = "Hit from cloudfront" if cached else "Miss from cloudfront"
        response = web.json_response({"events": events, "cursor": cursor}, headers={"X-Cache": x_cache})
        response.enable_compression()
        return response


@pytest.fixture
async def kalshi(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[RationedKalshi]:
    limiter = RationedKalshi(pages=14, others_per_s=0.0)
    app = web.Application()
    app.router.add_get("/trade-api/v2/events", limiter.events)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(venues.kalshi, "KALSHI_EVENTS_URL", str(server.make_url("/trade-api/v2/events")))
    monkeypatch.setattr(pmp, "build_llm_with_openrouter_fallback", market_llm(ranking=rank_one_per_venue))
    try:
        yield limiter
    finally:
        await server.close()


def _shorten_wall(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    pull = functools.partial(venues.kalshi_prefetch_events, wall_timeout=seconds)
    monkeypatch.setattr(venues, "kalshi_prefetch_events", pull)


async def _snapshot(question: MagicMock, qid: int) -> MarketSnapshot:
    """One question's market research, as the bot runs it, with Kalshi as the only venue."""
    asked = MagicMock(id_of_question=qid, title=question.title, question_text=question.question_text)
    asked.resolution_criteria = question.resolution_criteria
    asked.fine_print = ""
    asked.unit_of_measure = ""
    asked.open_time = None
    return await pmp.fetch_market_snapshot(asked, platforms=("kalshi",))


def _scan_log(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == venues.kalshi.logger.name]


def _harvested(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    """The scans' records as the telemetry archive keeps them once the run's log has expired."""
    where = dict.fromkeys(("run_id", "workflow", "artifact", "run_date", "log_file"), "")
    return parse_log_text("\n".join(_scan_log(caplog)), **where)["kalshi_catalogue"]


def _cached_tickers() -> list[str]:
    _, events = pmp._KALSHI_CACHE["events"]
    return [event["event_ticker"] for event in events]


async def test_a_throttled_scan_waits_its_turn_and_brings_back_the_whole_catalogue(
    kalshi: RationedKalshi, mock_question: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    """The catalogue costs more than a full allowance, so the scan has to be refused and carry on.

    Three questions start together and a fourth arrives later, as in a real run: all of them get the
    complete catalogue out of one scan.
    """
    kalshi.others_per_s = 40.0
    kalshi.cached_pages = {9, 10}

    with caplog.at_level(logging.INFO, logger=venues.kalshi.logger.name):
        snapshots = await asyncio.gather(*(_snapshot(mock_question, qid) for qid in (1, 2, 3)))
        snapshots.append(await _snapshot(mock_question, 4))

    assert kalshi.refused > 0, "the server never throttled, so this proved nothing"
    assert kalshi.served == list(range(kalshi.pages)), "each page is fetched once"
    whole_catalogue = [f"{raw['event_ticker']}-{page}" for page in range(kalshi.pages) for raw in _RAW_EVENTS]
    assert _cached_tickers() == whole_catalogue
    assert [snapshot.sources["kalshi"] for snapshot in snapshots] == [f"ok({len(whole_catalogue)})"] * 4
    assert all(snapshot.matches for snapshot in snapshots)
    assert pmp.kalshi_catalogue_fetch_failures() == 0
    (record,) = _harvested(caplog)
    assert len(_scan_log(caplog)) == 1, "one line for the scan, not one per refusal"
    assert (record["complete"], record["refusals"], record["refill_per_s"]) == (True, kalshi.refused, 200)
    # Loose, because a 4 s scan pins the true 40 only to within a page or so. Dropping our own spend from the
    # estimate, or charging ourselves for the cached pages, lands outside.
    assert 10 < record["others_tokens_per_s"] < 100


async def test_a_starved_scan_stops_at_its_wall_stays_loud_and_is_not_cached(
    kalshi: RationedKalshi, mock_question: MagicMock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Other callers spend everything that refills, so waiting cannot help.

    Every question still gets its answer about one wall after asking, the loss is reported, and once
    the others go quiet the next question gets the whole catalogue rather than a cached fragment.
    """
    wall_s = 4.0
    _shorten_wall(monkeypatch, wall_s)
    kalshi.others_per_s = kalshi.refill_per_s

    with caplog.at_level(logging.INFO, logger=venues.kalshi.logger.name):
        for wave in ((1, 2), (3,)):
            started = time.monotonic()
            snapshots = await asyncio.gather(*(_snapshot(mock_question, qid) for qid in wave))
            assert time.monotonic() - started < wall_s + 3.0, "a starved scan must not outlive its wall"
            assert [snapshot.sources["kalshi"] for snapshot in snapshots] == ["error(http_429)"] * len(wave)
            assert "events" not in pmp._KALSHI_CACHE

    assert pmp.kalshi_catalogue_fetch_failures() == 2, "one per lost scan, which is what turns the run red"
    assert [(record["complete"], record["others_tokens_per_s"]) for record in _harvested(caplog)] == [(False, 200)] * 2
    assert len(_scan_log(caplog)) <= 4, "a starved scan logs its summary and why it gave up, not every refusal"

    kalshi.others_per_s = 0.0
    kalshi.pages = 7
    kalshi.tokens = kalshi.limit
    recovered = await _snapshot(mock_question, 4)

    assert recovered.sources["kalshi"] == f"ok({kalshi.pages * len(_RAW_EVENTS)})"
    assert len(_cached_tickers()) == kalshi.pages * len(_RAW_EVENTS)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Retry-After": "1"},
        {"X-Ratelimit-Cost": "100", "X-Ratelimit-Limit": "600", "X-Ratelimit-Remaining": "0", "X-Ratelimit-Reset": "?"},
        {"X-Ratelimit-Cost": "100", "X-Ratelimit-Limit": "nan", "X-Ratelimit-Remaining": "0", "X-Ratelimit-Reset": "3"},
        {"X-Ratelimit-Cost": "0", "X-Ratelimit-Limit": "600", "X-Ratelimit-Remaining": "600", "X-Ratelimit-Reset": "0"},
    ],
    ids=["missing", "other-scheme", "not-a-number", "nan", "allowance-reads-full"],
)
async def test_a_429_without_usable_headers_still_backs_off_and_finishes(
    kalshi: RationedKalshi, mock_question: MagicMock, headers: dict[str, str]
) -> None:
    kalshi.refusal_headers = headers
    kalshi.pages = 2
    kalshi.tokens = 0.0

    snapshot = await _snapshot(mock_question, 1)

    assert snapshot.sources["kalshi"] == f"ok({kalshi.pages * len(_RAW_EVENTS)})"
    assert 0 < kalshi.refused < 5, "an unreadable refusal must not turn into a tight loop"


async def test_a_reset_far_beyond_the_wall_gives_up_at_once(kalshi: RationedKalshi, mock_question: MagicMock) -> None:
    """If Kalshi ever sends `reset` as a timestamp, the scan must fail loudly instead of sleeping."""
    kalshi.tokens = 0.0
    kalshi.refusal_headers = {
        "X-Ratelimit-Cost": "100",
        "X-Ratelimit-Limit": "600",
        "X-Ratelimit-Remaining": "0",
        "X-Ratelimit-Reset": "1797960000",
    }

    snapshot = await _snapshot(mock_question, 1)

    assert snapshot.sources["kalshi"] == "error(http_429)"
    assert kalshi.refused == 1
