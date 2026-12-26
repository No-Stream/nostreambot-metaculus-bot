"""Bounded process-run cache of complete reads, before caller verdict and presentation."""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import count
from time import monotonic
from typing import Protocol

from metaculus_bot.constants import LOCAL_SOURCE_CACHE_MAX_BYTES
from metaculus_bot.research import document_text, resolution_presentation
from metaculus_bot.research.fetch_ladder.digest import DigestFn, DigestPassages, bm25_digest
from metaculus_bot.research.fetch_ladder.policy import LadderPolicy
from metaculus_bot.research.fetch_ladder.throttle import matched_throttle_phrase
from metaculus_bot.research.fetch_ladder.verdict import HtmlVerdict, PageExtraction
from metaculus_bot.research.http_fetch import DatawrapperChartRef, pdf_parse_semaphore
from metaculus_bot.research.image_assets import ImageReadError, normalize_image
from metaculus_bot.research.image_leads import ImageLead
from metaculus_bot.research.page_digest import digest_image
from metaculus_bot.research.resolution_body_text import _truncate_with_marker
from metaculus_bot.research.resolution_fetch_result import FetchResult, FetchRoute
from metaculus_bot.research.source_documents import ParsedSource
from metaculus_bot.research.source_evidence import SourceExcerpt
from metaculus_bot.research.source_presentation import (
    digest_source,
    select_source_sections,
    source_inventory,
    source_text,
)
from metaculus_bot.research.wayback import WaybackSnapshot, snapshot_age_days, wayback_lead

_MAX_ENTRIES = 50
_MAX_DIGEST_ENTRIES = _MAX_ENTRIES
_TRANSIENT_DIGEST_OUTCOMES = frozenset({"api_error", "timeout", "empty_completion", "insufficient_budget"})
# Strong references prevent key collisions when Python reuses object IDs.
_DigestCacheKey = tuple[asyncio.AbstractEventLoop, str, str, str, DigestFn]


async def memoized_digest(
    url: str,
    text: str,
    query: str,
    digest: DigestFn,
    *,
    budget_seconds: float,
) -> DigestPassages:
    """Share one digest for the same source, text, query, and digest function in this run."""
    key = (asyncio.get_running_loop(), url, hashlib.sha256(text.encode("utf-8")).hexdigest(), query, digest)
    store = _STORE.get()
    cached = store.digests.get(key)
    if cached is not None:
        store.digests.move_to_end(key)
        return cached
    task = store.tasks.get(key)
    if task is None:
        task = asyncio.create_task(digest(text, query, budget_seconds=budget_seconds))
        store.tasks[key] = task
        task.add_done_callback(lambda completed: _finish_memoized_digest(key, completed))
    store.waiters[key] = store.waiters.get(key, 0) + 1
    try:
        return await asyncio.shield(task)
    finally:
        store.waiters[key] -= 1
        if not store.waiters[key]:
            store.waiters.pop(key)
            if not task.done():
                task.cancel()


def _finish_memoized_digest(key: _DigestCacheKey, task: asyncio.Task[DigestPassages]) -> None:
    store = _STORE.get()
    # `clear()` may have dropped this task, or replaced it under the same key, before it finished.
    if store.tasks.get(key) is not task:
        return
    store.tasks.pop(key)
    if task.cancelled() or task.exception() is not None:
        return
    result = task.result()
    if result.outcome not in _TRANSIENT_DIGEST_OUTCOMES:
        store.digests[key] = result
        while len(store.digests) > _MAX_DIGEST_ENTRIES:
            store.digests.popitem(last=False)


def _html_body_text(extraction: PageExtraction, chart_block: str) -> str:
    """The uncapped text a caller would present before its verdict and URL cap."""
    published = "" if extraction.chrome_metric_withheld else (extraction.text or "").strip()
    return "\n\n".join(part for part in (chart_block, published) if part)


def _throttled_result(
    *, url: str, http_status: int | None, content_type: str | None, route: FetchRoute, candidate: str, phrase: str
) -> FetchResult:
    return FetchResult(
        url=url,
        status="throttled",
        text="",
        http_status=http_status,
        content_type=content_type,
        route=route,
        throttle_phrase=phrase,
        throttle_chars=len(candidate.strip()),
    )


class ReadArtifact(Protocol):
    @property
    def url(self) -> str: ...

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult | None: ...


@dataclass(frozen=True, slots=True)
class HtmlRead:
    url: str
    http_status: int | None
    content_type: str | None
    extraction: PageExtraction
    chart_block: str
    datawrapper_charts: tuple[DatawrapperChartRef, ...]
    unreadable_embeds: tuple[str, ...]
    links: tuple[str, ...]
    routing_body: bytes
    image_leads: tuple[ImageLead, ...] = ()
    body: bytes = b""

    @property
    def retained_bytes(self) -> int:
        return len(self.body)

    def _prepare(self, policy: LadderPolicy, *, route: FetchRoute) -> tuple[HtmlVerdict, bool] | FetchResult | None:
        if policy.verdict.body_route(self.content_type or "", self.routing_body, self.url) != "html":
            return None
        candidate = _html_body_text(self.extraction, self.chart_block)
        phrase = matched_throttle_phrase(candidate)
        if phrase is not None:
            return _throttled_result(
                url=self.url,
                http_status=self.http_status,
                content_type=self.content_type,
                route=route,
                candidate=candidate,
                phrase=phrase,
            )
        read = policy.verdict.html(
            self.extraction, chart_block=self.chart_block, unreadable_embeds=list(self.unreadable_embeds)
        )
        floor = policy.thin_content_escalation_chars
        escalate = bool(
            floor is not None
            and not self.chart_block
            and (read.status != "success" or len(read.published_text.strip()) < floor)
        )
        return read, escalate

    def _result(
        self,
        policy: LadderPolicy,
        *,
        read: HtmlVerdict,
        escalate: bool,
        route: FetchRoute,
        text: str,
        passages: DigestPassages | None = None,
    ) -> FetchResult:
        evidence_passages: list[SourceExcerpt] = []
        if passages is None:
            passages_returned = None
            passages_grounded = None
            fallback_used = None
            digest_outcome = None
            digest_scope = None
        else:
            passages_returned = passages.passages_returned
            passages_grounded = passages.passages_grounded
            fallback_used = passages.fallback_used
            digest_outcome = passages.outcome
            digest_scope = passages.scope
            evidence_passages = [
                replace(excerpt, source_url=excerpt.source_url or self.url)
                for excerpt in passages.evidence_passages
                if excerpt.text and excerpt.text in text
            ]
        if read.status == "success" and not text.strip():
            raise RuntimeError(f"successful HTML verdict rendered blank text for {self.url}")
        return FetchResult(
            url=self.url,
            status=read.status,
            text=text if read.status == "success" else "",
            http_status=self.http_status,
            content_type=self.content_type,
            datawrapper_charts=list(self.datawrapper_charts),
            unreadable_embeds=list(self.unreadable_embeds),
            status_reason=read.status_reason,
            route=route,
            chrome_metric_withheld=self.extraction.chrome_metric_withheld,
            precision_rescued=self.extraction.precision_rescued,
            links=list(self.links) if policy.collect_links else [],
            escalate_rendered=escalate,
            passages_returned=passages_returned,
            passages_grounded=passages_grounded,
            fallback_used=fallback_used,
            digest_outcome=digest_outcome,
            digest_scope=digest_scope,
            evidence_passages=evidence_passages,
            image_leads=self.image_leads if policy.collect_links else (),
        )

    def _ordinary_result(
        self, policy: LadderPolicy, *, read: HtmlVerdict, escalate: bool, route: FetchRoute
    ) -> FetchResult:
        text = ""
        if read.status == "success":
            text = resolution_presentation._page_text_with_leads(
                read.published_text,
                self.url,
                list(self.unreadable_embeds) if policy.disclose_unreadable_embeds else [],
                self.chart_block,
                cap=policy.per_url_max_chars,
            )
        return self._result(
            policy,
            read=read,
            escalate=escalate,
            route=route,
            text=text,
        )

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult | None:
        del query, now
        prepared = self._prepare(policy, route=route)
        if prepared is None or isinstance(prepared, FetchResult):
            return prepared
        read, escalate = prepared
        return self._ordinary_result(policy, read=read, escalate=escalate, route=route)

    async def present_html(
        self,
        policy: LadderPolicy,
        *,
        query: str,
        route: FetchRoute,
        now: datetime,
        budget_seconds: float,
    ) -> FetchResult | None:
        del now
        started = monotonic()
        prepared = await asyncio.to_thread(self._prepare, policy, route=route)
        if prepared is None or isinstance(prepared, FetchResult):
            return prepared
        read, escalate = prepared
        ordinary = await asyncio.to_thread(self._ordinary_result, policy, read=read, escalate=escalate, route=route)
        if read.status != "success" or policy.per_url_max_chars is None:
            return ordinary
        if len(read.published_text.strip()) <= policy.per_url_max_chars:
            return ordinary
        digest_budget = budget_seconds - (monotonic() - started)
        digest = policy.digest or bm25_digest
        if digest_budget <= 0.0 and policy.digest is not None:
            passages = await bm25_digest(read.published_text, query, budget_seconds=0.0)
            passages = replace(passages, outcome="insufficient_budget", fallback_used=True)
        else:
            passages = await memoized_digest(self.url, read.published_text, query, digest, budget_seconds=digest_budget)

        if not passages.passages:
            outcome = passages.outcome
            if outcome == "valid_empty" or outcome == "empty_page":
                read = replace(
                    read, status="no_resolving_content", status_reason="no_matching_passage", published_text=""
                )
            else:
                read = replace(read, status="error", status_reason=None, published_text="")
            return self._result(
                policy,
                read=read,
                escalate=escalate,
                route=route,
                text="",
                passages=passages,
            )

        rendered = await asyncio.to_thread(
            document_text.render_flat_passages, passages.passages, query=query, max_chars=None
        )
        if any(excerpt.retrieval_method == "bm25_candidate" for excerpt in passages.evidence_passages):
            rendered = (
                "BM25-ranked candidate excerpts from the source text; the page extractor did not verify their relevance.\n\n"
                + rendered
            )
        text = await asyncio.to_thread(
            resolution_presentation._page_text_with_leads,
            rendered,
            self.url,
            list(self.unreadable_embeds) if policy.disclose_unreadable_embeds else [],
            self.chart_block,
            cap=policy.per_url_max_chars,
        )
        return self._result(
            policy,
            read=read,
            escalate=escalate,
            route=route,
            text=text,
            passages=passages,
        )


@dataclass(frozen=True, slots=True)
class TextRead:
    url: str
    text: str
    http_status: int | None
    content_type: str | None
    lead: str = ""
    routing_body: bytes = b""
    body: bytes = b""

    @property
    def retained_bytes(self) -> int:
        return len(self.body)

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult | None:
        del query, now
        if policy.verdict.body_route(self.content_type or "", self.routing_body, self.url) != "text":
            return None
        phrase = matched_throttle_phrase(self.text)
        if phrase is not None:
            return _throttled_result(
                url=self.url,
                http_status=self.http_status,
                content_type=self.content_type,
                route=route,
                candidate=self.text,
                phrase=phrase,
            )
        if self.lead:
            body = resolution_presentation._lead_then_capped_body(
                self.lead, self.text, self.url, cap=policy.per_url_max_chars
            )
        elif policy.per_url_max_chars is None:
            body = self.text
        else:
            body = _truncate_with_marker(self.text, policy.per_url_max_chars, self.url)
        floor = policy.thin_content_escalation_chars
        return FetchResult(
            url=self.url,
            status="success",
            text=body,
            http_status=self.http_status,
            content_type=self.content_type,
            route=route,
            escalate_rendered=floor is not None and len(self.text) < floor,
        )


@dataclass(frozen=True, slots=True)
class PdfRead:
    url: str
    http_status: int
    content_type: str | None
    body: bytes = b""

    @property
    def retained_bytes(self) -> int:
        return len(self.body)

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult | None:
        del now
        if policy.verdict.body_route(self.content_type or "", b"%PDF-", self.url) != "document":
            return None
        pdf = cached_document(self.url)
        if pdf is None:
            return None
        read = policy.verdict.document(pdf, query=query, max_chars=policy.per_url_max_chars, source_url=self.url)
        return FetchResult(
            url=self.url,
            status=read.status,
            text=read.text,
            http_status=self.http_status,
            content_type=self.content_type,
            status_reason=read.status_reason,
            route=route,
        )


@dataclass(frozen=True, slots=True)
class SourceRead:
    """A complete bounded local parse, presented according to the current caller policy."""

    url: str
    http_status: int
    content_type: str | None
    source: ParsedSource
    body: bytes = b""

    @property
    def retained_bytes(self) -> int:
        return self.source.retained_bytes + len(self.body)

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult:
        del now
        if policy.caller == "gap_fill_v2" and self.source.kind != "word":
            text = source_inventory(self.source)
            navigation_only = True
        elif policy.caller == "gap_fill_v2":
            text = source_text(select_source_sections(self.source))
            navigation_only = False
        else:
            if policy.per_url_max_chars is None:
                raise RuntimeError("resolution-source local reads require a presentation cap")
            digest = digest_source(
                self.source,
                query=query,
                source_url=self.url,
                max_chars=policy.per_url_max_chars,
            )
            text = digest.block if digest.passages else ""
            navigation_only = False
        if not text.strip():
            return FetchResult(
                url=self.url,
                status="no_resolving_content",
                text="",
                http_status=self.http_status,
                content_type=self.content_type,
                status_reason="no_matching_passage",
                route=route,
                local_kind=self.source.kind,
            )
        return FetchResult(
            url=self.url,
            status="success",
            text=text,
            http_status=self.http_status,
            content_type=self.content_type,
            route=route,
            local_kind=self.source.kind,
            navigation_only=navigation_only,
        )


@dataclass(frozen=True, slots=True)
class ImageSource:
    url: str
    body: bytes
    content_type: str | None

    @property
    def retained_bytes(self) -> int:
        return len(self.body)


@dataclass(frozen=True, slots=True)
class ImageRead:
    source: ImageSource
    http_status: int

    @property
    def url(self) -> str:
        return self.source.url

    @property
    def retained_bytes(self) -> int:
        return self.source.retained_bytes

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult:
        del query, now
        if policy.caller != "gap_fill_v2":
            return FetchResult(
                url=self.url,
                status="unsupported_type",
                text="",
                http_status=self.http_status,
                content_type=self.source.content_type,
                status_reason="image_needs_reader",
                route=route,
            )
        return FetchResult(
            url=self.url,
            status="success",
            text=f"Raster image retained for local viewing: {self.url}",
            http_status=self.http_status,
            content_type=self.source.content_type,
            route=route,
            local_kind="image",
            navigation_only=True,
        )

    async def present_image(
        self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime, budget_seconds: float
    ) -> FetchResult:
        if policy.caller == "gap_fill_v2":
            return self.present(policy, query=query, route=route, now=now)
        started = monotonic()
        try:
            image = await asyncio.to_thread(normalize_image, self.source.body, source_url=self.url, final_url=self.url)
        except ImageReadError:
            return FetchResult(
                url=self.url,
                status="unreadable_document",
                text="",
                http_status=self.http_status,
                content_type=self.source.content_type,
                status_reason="malformed",
                route=route,
            )
        text = await digest_image(image.png_bytes, query, budget_seconds=budget_seconds - (monotonic() - started))
        if not text:
            return FetchResult(
                url=self.url,
                status="error",
                text="",
                http_status=self.http_status,
                content_type=self.source.content_type,
                status_reason="image_reader_failed",
                route=route,
            )
        capped_text = (
            _truncate_with_marker(text, policy.per_url_max_chars, self.url) if policy.per_url_max_chars else text
        )
        return FetchResult(
            url=self.url,
            status="success",
            text=capped_text,
            http_status=self.http_status,
            content_type=self.source.content_type,
            route=route,
        )


@dataclass(frozen=True, slots=True)
class WaybackRead:
    """A dated archive capture plus the complete read made from its bytes."""

    url: str
    snapshot: WaybackSnapshot
    artifact: ReadArtifact
    live_status: str
    live_http_status: int | None
    live_content_type: str | None
    live_failure_class: str | None
    live_exc: str | None
    live_server: str | None

    @property
    def retained_bytes(self) -> int:
        return getattr(self.artifact, "retained_bytes", 0)

    def lead(self, now: datetime) -> str:
        """The archived-copy disclosure every reading of this capture owes."""
        age_days = snapshot_age_days(self.snapshot, now)
        if age_days is None:
            raise RuntimeError(f"archived copy of {self.url} has no usable capture date")
        return wayback_lead(self.snapshot, age_days, self.live_status)

    def present(self, policy: LadderPolicy, *, query: str, route: FetchRoute, now: datetime) -> FetchResult | None:
        uncapped_policy = replace(policy, per_url_max_chars=None)
        snapshot_read = self.artifact.present(uncapped_policy, query=query, route=route, now=now)
        if snapshot_read is None:
            return None
        if snapshot_read.status != "success":
            return replace(snapshot_read, url=self.url, route="wayback")
        age_days = snapshot_age_days(self.snapshot, now)
        max_age_days = policy.wayback_max_age_days
        if age_days is None or (max_age_days is not None and age_days > max_age_days):
            return FetchResult(
                url=self.url,
                status="stale_data",
                text="",
                http_status=self.live_http_status,
                content_type=self.live_content_type,
                failure_class=self.live_failure_class,
                exc=self.live_exc,
                server=self.live_server,
                route="wayback",
            )
        lead = self.lead(now)
        return replace(
            snapshot_read,
            url=self.url,
            text=resolution_presentation._lead_then_capped_body(
                lead, snapshot_read.text, self.url, cap=policy.per_url_max_chars
            ),
            route="wayback",
        )

    async def present_html(
        self,
        policy: LadderPolicy,
        *,
        query: str,
        route: FetchRoute,
        now: datetime,
        budget_seconds: float,
    ) -> FetchResult | None:
        if isinstance(self.artifact, HtmlRead):
            snapshot_read = await self.artifact.present_html(
                policy,
                query=query,
                route=route,
                now=now,
                budget_seconds=budget_seconds,
            )
        elif isinstance(self.artifact, ImageRead):
            snapshot_read = await self.artifact.present_image(
                policy, query=query, route=route, now=now, budget_seconds=budget_seconds
            )
        else:
            snapshot_read = await asyncio.to_thread(
                self.artifact.present,
                policy,
                query=query,
                route=route,
                now=now,
            )
        if snapshot_read is None:
            return None
        if snapshot_read.status != "success":
            return replace(snapshot_read, url=self.url, route="wayback")
        age_days = snapshot_age_days(self.snapshot, now)
        max_age_days = policy.wayback_max_age_days
        if age_days is None or (max_age_days is not None and age_days > max_age_days):
            return FetchResult(
                url=self.url,
                status="stale_data",
                text="",
                http_status=self.live_http_status,
                content_type=self.live_content_type,
                failure_class=self.live_failure_class,
                exc=self.live_exc,
                server=self.live_server,
                route="wayback",
            )
        lead = self.lead(now)
        text = await asyncio.to_thread(
            resolution_presentation._lead_then_capped_body,
            lead,
            snapshot_read.text,
            self.url,
            cap=policy.per_url_max_chars,
        )
        return replace(snapshot_read, url=self.url, text=text, route="wayback")


@dataclass(slots=True)
class _Entry:
    artifact: ReadArtifact
    route: FetchRoute
    aliases: set[str]
    sequence: int


@dataclass(slots=True)
class _Store:
    aliases: OrderedDict[str, _Entry] = field(default_factory=OrderedDict)
    entries: OrderedDict[int, _Entry] = field(default_factory=OrderedDict)
    sequences: count[int] = field(default_factory=count)
    digests: OrderedDict[_DigestCacheKey, DigestPassages] = field(default_factory=OrderedDict)
    tasks: dict[_DigestCacheKey, asyncio.Task[DigestPassages]] = field(default_factory=dict)
    waiters: dict[_DigestCacheKey, int] = field(default_factory=dict)
    documents: OrderedDict[str, document_text.PdfText] = field(default_factory=OrderedDict)


_DEFAULT_STORE = _Store()
_STORE = ContextVar("run_cache", default=_DEFAULT_STORE)


@contextmanager
def cache_scope() -> Iterator[None]:
    """Share fresh fetches, digests and documents with child tasks until the scope exits."""
    token = _STORE.set(_Store())
    try:
        yield
    finally:
        _STORE.reset(token)


def documents() -> OrderedDict[str, document_text.PdfText]:
    return _STORE.get().documents


def cached_document(url: str) -> document_text.PdfText | None:
    """Return the parsed PDF and mark it recently used."""
    cache = documents()
    pdf = cache.get(url)
    if pdf is not None:
        cache.move_to_end(url)
    return pdf


def aliases_for(url: str) -> frozenset[str]:
    store = _STORE.get()
    entry = store.aliases.get(url)
    return frozenset() if entry is None else frozenset(entry.aliases)


async def get(url: str, *, policy: LadderPolicy, query: str, now: datetime, budget_s: float) -> FetchResult | None:
    store = _STORE.get()
    entry = store.aliases.get(url)
    if entry is None:
        return None
    if isinstance(entry.artifact, SourceRead):
        presentation = _present_source(
            entry.artifact, policy, query=query, route=entry.route, now=now, budget_s=budget_s
        )
    elif isinstance(entry.artifact, ImageRead):
        presentation = entry.artifact.present_image(
            policy, query=query, route=entry.route, now=now, budget_seconds=budget_s
        )
    elif isinstance(entry.artifact, (HtmlRead, WaybackRead)):
        presentation = entry.artifact.present_html(
            policy,
            query=query,
            route=entry.route,
            now=now,
            budget_seconds=budget_s,
        )
    else:
        presentation = asyncio.to_thread(entry.artifact.present, policy, query=query, route=entry.route, now=now)
    result = await asyncio.wait_for(presentation, timeout=max(0.0, budget_s))
    if result is None:
        if store.aliases.get(url) is entry:
            store.aliases.pop(url)
            entry.aliases.discard(url)
            if not entry.aliases:
                store.entries.pop(entry.sequence, None)
        return None
    if store.aliases.get(url) is entry:
        store.aliases.move_to_end(url)
        store.entries.move_to_end(entry.sequence)
    return replace(result, cache_hit=True)


async def _present_source(
    artifact: SourceRead,
    policy: LadderPolicy,
    *,
    query: str,
    route: FetchRoute,
    now: datetime,
    budget_s: float,
) -> FetchResult:
    """Present cached source text under the parser gate without leaking a slot on cancellation."""
    started = monotonic()
    gate = pdf_parse_semaphore()
    await asyncio.wait_for(gate.acquire(), timeout=max(0.0, budget_s))
    remaining_s = budget_s - (monotonic() - started)
    if remaining_s <= 0.0:
        gate.release()
        raise TimeoutError
    worker = asyncio.create_task(asyncio.to_thread(artifact.present, policy, query=query, route=route, now=now))
    release_gate_here = True
    try:
        try:
            return await asyncio.wait_for(asyncio.shield(worker), timeout=remaining_s)
        except TimeoutError:
            release_gate_here = False
            worker.add_done_callback(lambda task: _release_source_gate(task, gate))
            raise
        except asyncio.CancelledError:
            release_gate_here = False
            worker.add_done_callback(lambda task: _release_source_gate(task, gate))
            raise
    finally:
        if release_gate_here:
            gate.release()


def _release_source_gate(worker: asyncio.Task[FetchResult], gate: asyncio.Semaphore) -> None:
    try:
        worker.exception()
    except asyncio.CancelledError:
        pass
    finally:
        gate.release()


def put(requested_url: str, artifact: ReadArtifact, *, route: FetchRoute, aliases: Iterable[str] = ()) -> None:
    store = _STORE.get()
    cache_aliases = {requested_url, artifact.url, *aliases}
    entry = _Entry(artifact=artifact, route=route, aliases=cache_aliases, sequence=next(store.sequences))
    store.entries[entry.sequence] = entry
    for key in cache_aliases:
        previous = store.aliases.get(key)
        if previous is not None:
            previous.aliases.discard(key)
            if not previous.aliases:
                store.entries.pop(previous.sequence, None)
        store.aliases[key] = entry
        store.aliases.move_to_end(key)
    _evict_to_bounds()


def _evict_to_bounds() -> None:
    store = _STORE.get()
    while len(store.entries) > _MAX_ENTRIES or _retained_bytes() > LOCAL_SOURCE_CACHE_MAX_BYTES:
        _, entry = store.entries.popitem(last=False)
        for alias in entry.aliases:
            if store.aliases.get(alias) is entry:
                store.aliases.pop(alias)


def _retained_bytes() -> int:
    store = _STORE.get()
    return sum(getattr(entry.artifact, "retained_bytes", 0) for entry in store.entries.values())


def _mark_recently_used(url: str) -> None:
    store = _STORE.get()
    store.aliases.move_to_end(url)
    store.entries.move_to_end(store.aliases[url].sequence)


def local_source_for(url: str) -> ParsedSource | None:
    artifact = source_read_for(url)
    if not isinstance(artifact, SourceRead):
        return None
    _mark_recently_used(url)
    return artifact.source


def archived_read_for(url: str) -> WaybackRead | None:
    """The archived capture standing in for ``url``, or None when its live response was read."""
    entry = _STORE.get().aliases.get(url)
    return entry.artifact if entry is not None and isinstance(entry.artifact, WaybackRead) else None


def source_read_for(url: str) -> SourceRead | HtmlRead | TextRead | PdfRead | ImageRead | None:
    """The read held for ``url``; an archived one owes :meth:`WaybackRead.lead` wherever it is shown."""
    store = _STORE.get()
    entry = store.aliases.get(url)
    if entry is None:
        return None
    artifact = entry.artifact
    if isinstance(artifact, WaybackRead):
        artifact = artifact.artifact
    return artifact if isinstance(artifact, (SourceRead, HtmlRead, TextRead, PdfRead, ImageRead)) else None


def image_source_for(url: str) -> ImageSource | None:
    artifact = source_read_for(url)
    if not isinstance(artifact, ImageRead):
        return None
    _mark_recently_used(url)
    return artifact.source


def with_lead(artifact: ReadArtifact, lead: str, *, url: str) -> ReadArtifact:
    if not isinstance(artifact, TextRead):
        raise TypeError("a provenance lead can only decorate a text read")
    return replace(artifact, url=url, lead=lead)


def clear() -> None:
    store = _STORE.get()
    for task in store.tasks.values():
        task.cancel()
    store.tasks.clear()
    store.digests.clear()
    store.aliases.clear()
    store.entries.clear()


def cacheable(artifact: ReadArtifact) -> bool:
    """Whether the successful artifact is reusable; throttle interstitials stay retryable."""
    if isinstance(artifact, HtmlRead):
        candidate = _html_body_text(artifact.extraction, artifact.chart_block)
        return matched_throttle_phrase(candidate) is None
    if isinstance(artifact, TextRead):
        return matched_throttle_phrase(artifact.text) is None
    if isinstance(artifact, WaybackRead):
        return cacheable(artifact.artifact)
    return True
