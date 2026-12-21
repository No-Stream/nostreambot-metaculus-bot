"""Gemini grounded search research provider.

Uses the `google-genai` SDK directly (NOT via OpenRouter) so we get real
first-party Google Search grounding rather than OpenRouter's Exa-backed web
plugin. This adds a genuinely distinct search index to the ensemble — the
Metaculus Fall 2025 writeup identified research breadth as the single
strongest predictor of winning bots.

Mirrors `_native_search_provider` in `research_providers.py` for consistency.
"""

import asyncio
import functools
import logging
import os
import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

from forecasting_tools.data_models.questions import MetaculusQuestion
from google import genai
from google.genai import types as genai_types

from metaculus_bot.constants import (
    GEMINI_SEARCH_DEFAULT_MODEL,
    GEMINI_SEARCH_HTTP_ATTEMPTS,
    GEMINI_SEARCH_HTTP_TIMEOUT_MS,
    GEMINI_SEARCH_LINK_RESOLVE_TIMEOUT_S,
    GEMINI_SEARCH_MODEL_ENV,
    GEMINI_SEARCH_THINKING_LEVEL,
    GEMINI_SEARCH_TIMEOUT,
    GOOGLE_API_KEY_ENV,
)
from metaculus_bot.prompts import web_research_prompt
from metaculus_bot.research.gemini_client_config import build_gemini_http_options, gemini_thinking_config
from metaculus_bot.research.gemini_usage import log_gemini_usage
from metaculus_bot.research.provider_diagnostics import record_provider_detail
from metaculus_bot.research.providers import ResearchCallable
from metaculus_bot.research.raw_log import record_raw_research
from metaculus_bot.research.search_redirects import (
    SEARCH_REDIRECT_HOST,
    SEARCH_REDIRECT_PATH_PREFIX,
    is_search_redirect,
    resolve_search_redirects,
)
from metaculus_bot.research.url_context_telemetry import (
    URL_RETRIEVAL_SUCCESS,
    extract_url_context_telemetry,
)

logger = logging.getLogger(__name__)

__all__ = [
    "build_gemini_client",
    "extract_url_context_telemetry",
    "gemini_search_provider",
    "invoke_gemini_grounded",
]

# The copied token is base64url, so a match stops at the punctuation around it. It also cannot match
# the prompt's own "grounding-api-redirect/..." example.
_SEARCH_REDIRECT_URL = (
    rf"https?://{re.escape(SEARCH_REDIRECT_HOST)}{re.escape(SEARCH_REDIRECT_PATH_PREFIX)}[A-Za-z0-9_=%-]+"
)
# A markdown link, or a search link the model wrote without a label (``[(url)]``, ``(url)``).
_CITED_LINK_RE = re.compile(
    r"\[(?P<label>(?:[^\[\]]|\[[^\[\]]*\])*)\]\((?P<url>https?://[^)\s]+)\)" + rf"|(?P<bare>{_SEARCH_REDIRECT_URL})"
)
_NO_CONFIRMED_LINK_NOTE = (
    "[link not auto-checked] A simple automatic check could not confirm any link in this answer. It did search the "
    "web or read pages, so it is probably still right.\n\n"
)
# A link whose label IS a source-tier tag (``[A: NOAA](url)``), optionally inside one more
# bracket pair (``[[A: NOAA](url)]``); the conditional group takes the closing bracket only
# when it took the opening one.
_TIER_TAG_LINK_LABEL_RE = re.compile(
    r"(?P<outer>\[)?\[(?P<tag>[A-D]: [^\[\]\n]+)\]\((?P<url>https?://[^)\s]+)\)(?(outer)\])"
)


@functools.lru_cache(maxsize=1)
def _cached_client_for_key(api_key: str) -> genai.Client:
    """Process-global cached genai.Client keyed on API key.

    SDK clients are designed to be long-lived; keeping one across a backtest
    lets TLS connections and HTTP/2 multiplexing be reused across the ~thousands
    of calls the Gemini provider + gap-fill make per round. Keyed on api_key so
    a rotated key (rare) produces a fresh client.

    The retry ladder rides on the CLIENT rather than the per-request options because the
    SDK builds its tenacity retryer once at construction from
    ``http_options.retry_options``; a bare client stops after one attempt (see
    ``research/gemini_client_config``).
    """
    return genai.Client(
        api_key=api_key,
        http_options=build_gemini_http_options(
            timeout_ms=GEMINI_SEARCH_HTTP_TIMEOUT_MS, attempts=GEMINI_SEARCH_HTTP_ATTEMPTS
        ),
    )


def build_gemini_client() -> genai.Client:
    """Return the cached google-genai Client for the operator's personal Gemini key.

    Reads GOOGLE_API_KEY (the operator's personal Google AI Studio key — in CI
    populated from ``secrets.GEMINI_API_KEY``). There is no Metaculus-donated
    Gemini key on the google-genai side; the donated path only exists for
    OpenRouter-routed Gemini models. Raises ValueError if the key is missing
    so misconfiguration is loud.
    """
    api_key = os.getenv(GOOGLE_API_KEY_ENV)
    if not api_key:
        raise ValueError(f"{GOOGLE_API_KEY_ENV} must be set to use the Gemini search provider")
    return _cached_client_for_key(api_key)


def _resolve_model(model_slug: str | None) -> str:
    return model_slug or os.getenv(GEMINI_SEARCH_MODEL_ENV, GEMINI_SEARCH_DEFAULT_MODEL)


_URL_CONTEXT_NONE_MARKER = "_url_context: none_"
_URL_CONTEXT_HEADER = "### URL Context Fetches"


def _format_url_context_marker(reported: bool, entries: list[tuple[str, str]]) -> str:
    """Build the greppable url_context telemetry block appended to persisted research.

    Only SUCCESSFUL fetches are listed inline (under ``### URL Context Fetches``) — those URLs were
    genuinely read, so they are real research context. Any other reported state (fired but fetched
    nothing, or every retrieval failed) collapses to the terse ``_url_context: none_`` marker, so a
    'did nothing useful' run never pushes failed/dead URLs at the forecaster. No url_context signal
    at all → empty string (no marker). Failed-fetch URLs are still captured in the INFO logs for
    auditing, just not in the forecaster-facing research blob.
    """
    successes = [
        (status, url)
        for status, url in entries
        if status == URL_RETRIEVAL_SUCCESS and url and not is_search_redirect(url)
    ]
    if successes:
        lines = ["", "", _URL_CONTEXT_HEADER]
        lines.extend(f"{status} — {url}" for status, url in successes)
        return "\n".join(lines)
    if reported:
        return f"\n\n{_URL_CONTEXT_NONE_MARKER}"
    return ""


# Gemini writes its OWN hierarchical citation indices — ``[2.4.1]``, ``[1.1.1, 1.1.2]``,
# ``[A: NASA, 1.1.2]`` — indexing a source list that does not exist on our side, alongside the
# resolvable ``[N]`` markers this formatter adds to verified search links.
# 173 of 323 archived sections carry them and 163 carry BOTH families, so half the corpus hands a
# forecaster a bracket field where some brackets resolve and some are decoration, with nothing to
# tell them apart (scratch/residual_2026-08-31/gemini_search_audit/cutB_pattern.md §3.1).
#
# A dotted run only counts as an index when it is DELIMITED the way a citation is — sitting at a
# group edge or against whitespace/``,``/``;``/``:`` — and when every component is at most two
# digits. Both bounds are measured, not guessed: across the 2,609 archived bracket groups that
# hold a dotted token, first components run 1..6 and the largest component anywhere is 39. The
# two-digit bound is therefore comfortably above real indices while excluding the content classes
# that would otherwise match — a year (``[2026.08]``), an IP octet (``[192.168.1.1]``) — and the
# delimiter rule excludes a quantity (``[3.8%]``, ``[$1.5]``, ``[1.5 million]``) and a version
# (``[v2.1.3]``). Zero of those 2,609 groups is anything but a citation index (validation:
# scratch/next_season_bundle_2026-09/item3_citation_strip/VALIDATION.md).
#
# A group is a single-line bracketed run with no nested bracket; a multi-line or nested one is
# markdown structure. ``pre`` captures the space in front, so deleting a whole group takes it along.
_BRACKET_GROUP_RE = re.compile(r"(?P<pre>(?<=\S) )?\[(?P<inner>[^\[\]\n]*)\]")
_CITATION_INDEX_RE = re.compile(r"(?<![^\s,;:])\d{1,2}(?:\.\d{1,2})+(?=\s*(?:[,;:]|$))")


def _tidy_group_item(item: str) -> str:
    """Normalize one comma/semicolon item of a bracket group after index removal.

    Drops the separator a removed index left behind (``2.1.4: A`` -> ``A``,
    ``A: official 2.4.1`` -> ``A: official``) and collapses the whitespace it opened up.
    """
    return re.sub(r"\s+", " ", item).strip().strip(":").strip()


def _strip_model_citation_indices(text: str) -> str:
    """Remove Gemini's self-authored hierarchical citation indices from bracket groups.

    Runs after the link rewrite. Our markers are plain integers, so they survive this pass
    untouched; only dotted model-authored runs go.

    A group emptied of everything but punctuation is removed along with one preceding space, so
    ``"office [1.1.1, 1.1.2]. He"`` reads ``"office. He"`` rather than ``"office . He"``.
    Idempotent: a second pass finds no qualifying token.
    """

    def replace(match: re.Match[str]) -> str:
        inner = match.group("inner")
        stripped_inner = _CITATION_INDEX_RE.sub("", inner)
        if stripped_inner == inner:
            return match.group(0)
        # Splitting on a captured separator keeps the model's own ``;`` versus ``,``. An item that is
        # nothing but punctuation once its index is gone said only the index, so it goes too.
        parts = ["", *re.split(r"([,;])", stripped_inner)]
        items = zip(parts[::2], map(_tidy_group_item, parts[1::2]), strict=True)
        kept = [(separator, item) for separator, item in items if any(char.isalnum() for char in item)]
        if not kept:
            return ""
        first, rest = kept[0][1], kept[1:]
        joined = first + "".join(f"{separator} {item}" for separator, item in rest)
        return f"{match.group('pre') or ''}[{joined}]"

    return _BRACKET_GROUP_RE.sub(replace, text)


def _render_sources_section(sources: Sequence[tuple[int, str, str]]) -> str:
    """Render the trailing ``### Sources`` block from numbered, resolved targets."""
    if not sources:
        return ""
    lines = ["", "", "### Sources"]
    lines.extend(f"[{number}] {domain} — {url}" for number, domain, url in sources)
    return "\n".join(lines)


def _bracket_tier_tag_link_labels(text: str) -> str:
    """Rewrite a tier-tag link label to ``[[A: NOAA]](url)``, which renders ``[A: NOAA] [N]``.

    Once the prompt asked tags to name the outlet, Gemini started using the tag as the link's
    "source name" (4 of 5 responses in the 2026-09-24 named-tag probe, 95 of about 101 tags).
    A plain label renders without its brackets (``A: NOAA [1]``) and a wrapped one as
    ``[A: NOAA [1]]``, but the forecaster's ladder reads tags in the ``[A: ...]`` shape.
    """
    return _TIER_TAG_LINK_LABEL_RE.sub(lambda match: f"[[{match.group('tag')}]]({match.group('url')})", text)


def _cited_urls(text: str) -> list[str]:
    return [match.group("bare") or match.group("url") for match in _CITED_LINK_RE.finditer(text)]


def _rewrite_cited_links(
    text: str,
    resolved_redirects: dict[str, str],
    read_urls: set[str],
) -> tuple[str, list[tuple[int, str, str]], set[str], set[str]]:
    """Number the links that check out, and keep the URL of the ones that don't.

    Returns the text, the numbered sources, the verified URLs and the unverified URLs.
    """
    source_numbers: dict[str, int] = {}
    sources: list[tuple[int, str, str]] = []
    verified_urls: set[str] = set()
    unverified_urls: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        cited_url = match.group("bare") or match.group("url")
        # A label that is itself the URL says nothing the number or the kept URL doesn't.
        label = "" if match.group("bare") or "://" in match.group("label") else match.group("label")
        target = cited_url if cited_url in read_urls else resolved_redirects.get(cited_url)
        if target is None:
            unverified_urls.add(cited_url)
            return f"{f'{label} ({cited_url})' if label else cited_url} [link not auto-checked]"
        verified_urls.add(cited_url)
        if target not in source_numbers:
            source_numbers[target] = len(sources) + 1
            hostname = urlsplit(target).hostname or target
            sources.append((source_numbers[target], hostname.removeprefix("www."), target))
        marker = f"[{source_numbers[target]}]"
        return f"{label} {marker}" if label else marker

    return _CITED_LINK_RE.sub(replace, text), sources, verified_urls, unverified_urls


def _shows_research(response: genai_types.GenerateContentResponse) -> bool:
    """Whether anything shows that this response searched or read a page.

    Google often omits its search record (``grounding_metadata``), so a search link copied into the
    text counts too: only the search tool hands those out.
    """
    metadata = response.candidates[0].grounding_metadata if response.candidates else None
    if metadata is not None and (metadata.web_search_queries or metadata.grounding_chunks):
        return True
    _reported, _n_total, n_read, _entries = extract_url_context_telemetry(response)
    return n_read > 0 or re.search(_SEARCH_REDIRECT_URL, response.text or "") is not None


def _format_grounded_response(
    response: genai_types.GenerateContentResponse,
    resolved_redirects: dict[str, str] | None = None,
    *,
    qid: int | None = None,
    model: str | None = None,
) -> str:
    """Rewrite self-cited links and render resolved sources, or suppress an unresearched answer.

    Output format:
        <response text>

        ### Sources
        [1] <domain> — <resolved URL>
        [2] <domain> — <resolved URL>
        ...

    A response with no verified link is kept behind a one-line note when it shows that it searched
    or read a page. Only one that shows neither is suppressed, as recall rather than research.
    ``qid`` and ``model`` make the suppression warning and self-citation marker greppable.
    """
    text = response.text or ""
    if not text:
        return ""

    _reported, _n_url_total, _n_url_success, url_entries = extract_url_context_telemetry(response)
    read_urls = {
        url for status, url in url_entries if status == URL_RETRIEVAL_SUCCESS and url and not is_search_redirect(url)
    }
    text = _bracket_tier_tag_link_labels(text)
    cited_urls = _cited_urls(text)
    text, sources, verified_urls, unverified_urls = _rewrite_cited_links(text, resolved_redirects or {}, read_urls)

    logger.info(
        f"GEMINI_SELF_CITATION: question={qid} model={model} links={len(cited_urls)} "
        f"unique={len(set(cited_urls))} resolved={len(verified_urls)} "
        f"unverified={len(unverified_urls)} sources={len(sources)}"
    )
    if not verified_urls and not _shows_research(response):
        # Always 0 here, since a recorded query is enough to keep the answer; the archive's parser expects the field.
        logger.warning(f"GEMINI_UNGROUNDED_SUPPRESSED: question={qid} model={model} queries=0")
        record_provider_detail(qid, "gemini_search", {"sources": {"grounding": "error(ungrounded_suppressed)"}})
        return ""
    # ``verified_links=0`` on a kept answer is what tells the note path from a suppression.
    record_provider_detail(
        qid,
        "gemini_search",
        {"counts": {"verified_links": len(verified_urls), "unchecked_links": len(unverified_urls)}},
    )
    note = "" if verified_urls else _NO_CONFIRMED_LINK_NOTE
    return note + _strip_model_citation_indices(text) + _render_sources_section(sources)


async def _generate_grounded(
    client: genai.Client,
    model: str,
    prompt: str,
    config: genai_types.GenerateContentConfig,
    *,
    deadline: float,
    qid: int | None,
) -> genai_types.GenerateContentResponse:
    """One grounded call inside what is left of the shared wall, with its spend line and raw record."""
    remaining_s = deadline - asyncio.get_running_loop().time()
    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(model=model, contents=prompt, config=config),
            timeout=remaining_s,
        )
    except TimeoutError:
        logger.warning(
            f"GeminiSearch: {model} timed out after {max(remaining_s, 0.0):.0f}s "
            f"(what remained of the {GEMINI_SEARCH_TIMEOUT}s wall)"
        )
        raise

    # Before any formatting branch, so the tokens are recorded on the suppressed-response
    # paths too: an ungrounded response we refuse to publish was billed exactly like a
    # useful one, and a spend line that only covers the responses we kept would understate
    # the bill by precisely the wasted calls.
    log_gemini_usage(
        response,
        role="grounded_search",
        model=model,
        question=str(qid) if qid is not None else None,
    )

    # Capture the raw SDK response (text + grounding metadata: the actual Google
    # queries and sources) before formatting drops most of it.
    record_raw_research(qid=qid, provider="gemini_search", payload=response)
    return response


async def _resolve_cited_redirects(response: genai_types.GenerateContentResponse, *, deadline: float) -> dict[str, str]:
    """Resolve cited Google redirect URLs inside the remaining provider wall."""
    remaining_s = deadline - asyncio.get_running_loop().time()
    redirect_urls = [url for url in _cited_urls(response.text or "") if is_search_redirect(url)]
    return await resolve_search_redirects(
        redirect_urls, timeout_s=min(GEMINI_SEARCH_LINK_RESOLVE_TIMEOUT_S, remaining_s)
    )


async def invoke_gemini_grounded(
    prompt: str,
    *,
    model_slug: str | None = None,
    include_url_context: bool = True,
    qid: int | None = None,
) -> str:
    """Invoke Gemini with Google Search grounding and return formatted text.

    Used by the first-pass Gemini search provider;
    gap-fill uses OpenAI native search, not this google-genai grounded path.
    Enables the URL context tool alongside Google Search by default so the model
    can directly read specific URLs (e.g., resolution sources named in question
    fine print).

    Raises on SDK errors — callers decide whether to fail hard or soft.
    """
    client = build_gemini_client()
    model = _resolve_model(model_slug)

    tools: list[Any] = [{"google_search": {}}]
    if include_url_context:
        tools.append({"url_context": {}})

    # Thinking level is set explicitly rather than left at the model's default (HIGH on
    # gemini-3-flash-preview), which was most of this provider's token bill; see
    # GEMINI_SEARCH_THINKING_LEVEL. Still no max_tokens — capping output on a thinking
    # model truncates.
    config = genai_types.GenerateContentConfig(
        tools=tools,
        thinking_config=gemini_thinking_config(GEMINI_SEARCH_THINKING_LEVEL),
    )

    logger.info(f"GeminiSearch: calling {model} with grounding")
    deadline = asyncio.get_running_loop().time() + GEMINI_SEARCH_TIMEOUT
    response = await _generate_grounded(client, model, prompt, config, deadline=deadline, qid=qid)
    resolved_redirects = await _resolve_cited_redirects(response, deadline=deadline)
    formatted = _format_grounded_response(response, resolved_redirects, qid=qid, model=model)

    reported, n_url_total, n_url_success, url_entries = extract_url_context_telemetry(response)
    logger.info(
        f"GeminiSearch: got {len(formatted)} chars, {n_url_success}/{n_url_total} url_context fetches from {model}"
    )
    if url_entries:
        for status, url in url_entries:
            logger.info(f"GeminiSearch: url_context {status} — {url}")

    # Only annotate non-empty research; an empty result must stay empty so callers can soft-fail.
    if formatted:
        formatted += _format_url_context_marker(reported, url_entries)
    return formatted


def gemini_search_provider(
    model_slug: str | None = None,
    is_benchmarking: bool = False,
) -> ResearchCallable:
    """Research provider using Gemini with Google Search grounding.

    Mirrors the `_native_search_provider` contract (`MetaculusQuestion -> str`).
    """

    async def _fetch(question: MetaculusQuestion) -> str:
        prompt = web_research_prompt(
            question.question_text,
            resolution_criteria=question.resolution_criteria or "",
            fine_print=question.fine_print or "",
            # The MC ballot (None on other types): grounded search can only query candidate
            # names it has been shown (q44952 — zero retrieval on the eventual winner).
            options=getattr(question, "options", None),
            is_benchmarking=is_benchmarking,
            citation_style="search_links",
            allow_resolution_source_reading=True,
        )
        return await invoke_gemini_grounded(
            prompt, model_slug=model_slug, qid=getattr(question, "id_of_question", None)
        )

    return _fetch
