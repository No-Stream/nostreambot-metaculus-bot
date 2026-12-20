"""The two thin adapters from a :class:`KnownApiResult` to the two callers of rung 0.

One returns the gap-fill loop's ``ToolOutcome`` (method ``known_api``); one returns the
resolution-source fetcher's ``FetchResult`` (a success carries the rendered text, route
``known_api``). Detail: docs/research.md "Known-API registry".
"""

from __future__ import annotations

from typing import cast

from metaculus_bot.research.agentic.types import SourcedText, ToolOutcome
from metaculus_bot.research.known_api.result import KnownApiResult
from metaculus_bot.research.resolution_fetch_result import FetchResult, FetchRoute, FetchStatus
from metaculus_bot.research.workspace import workspace as current_workspace

KNOWN_API_METHOD = "known_api"
KNOWN_API_ROUTE = "known_api"

# A known-API status maps onto the fetcher's existing vocabulary; only ``ok`` carries text.
_STATUS_TO_FETCH_STATUS: dict[str, str] = {
    "ok": "success",
    "empty": "no_resolving_content",
    "not_found": "not_found",
    "error": "error",
}


def to_tool_outcome(result: KnownApiResult) -> ToolOutcome:
    """The gap-fill loop's outcome for a known-API result; ``method=known_api``, status verbatim."""
    sourced_texts = [SourcedText(source_url=item.source_url, text=item.text) for item in result.sourced_texts]
    if result.status == "ok" and not sourced_texts and result.source_url:
        sourced_texts.append(SourcedText(source_url=result.source_url, text=result.content_markdown))
    outcome = ToolOutcome(
        content_markdown=result.content_markdown,
        links=list(result.links),
        sourced_texts=sourced_texts if result.status == "ok" else [],
        method=KNOWN_API_METHOD,
        status=result.status,
        error_type=result.error_type,
    )
    workspace = current_workspace.get(None)
    if workspace is not None and result.local_payload is not None:
        name, body = result.local_payload
        outcome.local_file = workspace.save(result.source_url, body, filename=name)
    return outcome


def to_fetch_result(result: KnownApiResult, *, url: str, route: FetchRoute = KNOWN_API_ROUTE) -> FetchResult:
    """The resolution-source fetcher's result for a known-API answer; a success carries the text.

    ``route`` stays injectable for adapter-level tests and future callers, while the production
    default is the registered ``known_api`` route.
    """
    status = cast(FetchStatus, _STATUS_TO_FETCH_STATUS[result.status])
    workspace = current_workspace.get(None)
    if workspace is not None and result.local_payload is not None:
        name, body = result.local_payload
        workspace.save(url, body, filename=name)
    return FetchResult(
        url=url or result.source_url,
        status=status,
        text=result.content_markdown if result.status == "ok" else "",
        http_status=None,
        content_type=None,
        route=route,
        links=list(result.links),
    )
