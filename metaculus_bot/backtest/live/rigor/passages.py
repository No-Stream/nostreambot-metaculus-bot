import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from metaculus_bot.backtest.live.rigor.schemas import INTERNAL_TOOL_NAMES
from metaculus_bot.backtest.live.rigor.types import DeliveredEvidence, EvidencePassage
from metaculus_bot.constants import RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
from metaculus_bot.research.agentic.tool_backends import _bounded_passages
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.image_leads import _IMAGE_LEAD_LINE_PREFIX

UNTIERED_METHODS = frozenset({"local_navigation", "internal", "blocked", "error"})
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
_URL_TRAILING_PUNCT = ".,;:)]}>\"'"
_TRACKER_PARAM_PREFIXES = ("utm_",)
_TRACKER_PARAM_NAMES = frozenset({"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid", "spm"})
_METHOD_TO_TIER: dict[str, str] = {
    "document": "fetched",
    "rendered": "fetched",
    "plain": "fetched",
    "impersonate": "fetched",
    "wayback": "fetched",
    "derived_api": "fetched",
    "cache": "fetched",
    "pdf_local": "fetched",
    "digest_local": "fetched",
    "bm25_candidate": "fetched",
    "llm_extractive": "fetched",
    "known_api": "fetched",
    "image_local": "fetched",
    "run_python": "fetched",
    "local": "fetched",
    "search": "snippet",
    "news": "snippet",
}


def method_to_tier(method: str) -> str | None:
    return _METHOD_TO_TIER.get(method)


def normalize_url(url: str) -> str | None:
    candidate = url.strip().rstrip(_URL_TRAILING_PUNCT)
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host = parts.netloc.lower()
    if not host:
        return None
    path = parts.path.rstrip("/")
    kept_params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith(_TRACKER_PARAM_PREFIXES) and key.lower() not in _TRACKER_PARAM_NAMES
    ]
    return urlunsplit((scheme, host, path, urlencode(kept_params), ""))


def _iter_normalized_urls(text: str) -> Iterator[str]:
    for match in _URL_IN_TEXT_RE.finditer(text):
        normalized = normalize_url(match.group(0))
        if normalized is not None:
            yield normalized


def _surfaced_urls(arguments: dict[str, Any], outcome: ToolOutcome) -> list[str]:
    urls: list[str] = []
    requested = arguments.get("url")
    if isinstance(requested, str):
        urls.extend(_iter_normalized_urls(requested))
    urls.extend(_iter_normalized_urls(outcome.content_markdown))
    for link in outcome.links:
        normalized = normalize_url(link)
        if normalized is not None:
            urls.append(normalized)
    return urls


def tier_updates(tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome) -> dict[str, str]:
    if tool_name in INTERNAL_TOOL_NAMES or outcome.status != "ok":
        return {}
    tier = method_to_tier(outcome.method)
    if tier is None:
        return {}
    if tier == "fetched":
        requested = arguments.get("url")
        if isinstance(requested, str):
            return dict.fromkeys(_iter_normalized_urls(requested), tier)
        if outcome.method == "known_api":
            canonical_links = (normalize_url(link) for link in outcome.links)
            return {link: tier for link in canonical_links if link is not None}
        return {}
    return dict.fromkeys(_surfaced_urls(arguments, outcome), tier)


def passages_for(
    tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome, *, workspace_sources: dict[str, str]
) -> list[EvidencePassage]:
    method = outcome.method
    if outcome.status != "ok" or method in UNTIERED_METHODS or not method_to_tier(method):
        return []
    body = outcome.content_markdown
    cap = RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
    if outcome.sourced_texts:
        return [
            EvidencePassage(
                source_url=item.source_url,
                text=item.text,
                retrieval_method=method,
                content_origin="structured_data" if method == "known_api" else "provider_summary",
            )
            for item in outcome.sourced_texts
            if item.text.strip() and len(item.text) <= cap and item.text in body
        ]
    if tool_name == "run_python":
        inputs = arguments.get("input_files")
        if not inputs or not body.strip() or any(name not in workspace_sources for name in inputs):
            return []
        header = f"Code:\n{arguments['code']}\nInput files: {', '.join(inputs)}\nOutput:\n"
        if len(header) >= cap:
            return []
        text = header + body
        return [
            EvidencePassage(
                source_url=workspace_sources[inputs[0]],
                text=text[:cap],
                retrieval_method=method,
                content_origin="structured_data",
                clipped=outcome.truncated or len(text) > cap,
            )
        ]
    url = arguments.get("url")
    if not url:
        return []
    prefixes = ("[Partial document read:", "Navigation only;", "Archive members ", "Sheets ", _IMAGE_LEAD_LINE_PREFIX)
    page = re.sub(r"(?m)^\[truncated at \d+ of \d+ chars — call again with start_char=\d+\]$", "", body).rstrip("\n")
    return [
        EvidencePassage(
            source_url=url,
            text=text,
            retrieval_method=method,
            content_origin="generated_answer" if method == "document" else "source_text",
        )
        for paragraph in page.split("\n\n")
        if not paragraph.startswith(prefixes)
        for text in _bounded_passages(paragraph)
    ]


def _origin(passage: EvidencePassage) -> str:
    if passage.retrieval_method == "run_python":
        return "computed"
    return {
        "source_text": "page text",
        "provider_summary": "search snippet",
        "generated_answer": "generated reader answer",
        "structured_data": "structured data",
    }[passage.content_origin]


def _computed_prefix(passage: EvidencePassage, body: str) -> str:
    # The Python tool returns stdout alone. Include the code and inputs in its marked excerpt.
    if passage.retrieval_method != "run_python":
        return ""
    for separator in re.finditer(r"\nOutput:\n", passage.text):
        if body.startswith(passage.text[separator.end() :]):
            return passage.text[: separator.end()]
    raise ValueError("Computed evidence differs from the tool output")


def _marker_positions(text: str, passages: list[EvidencePassage], first_number: int) -> list[tuple[int, str]]:
    positions = []
    cursor = 0
    for index, passage in enumerate(passages):
        start = text.find(passage.text, cursor)
        if start < 0:
            break
        positions.append((start, f"[ev_{first_number + index}] "))
        cursor = start + len(passage.text)
    return positions


def mark_passages(
    body: str, passages: list[EvidencePassage], *, first_number: int, max_markup_chars: int, tool_call_id: str
) -> tuple[str, list[DeliveredEvidence]]:
    if not passages:
        return body, []
    prefix = _computed_prefix(passages[0], body)
    legend = "Evidence: " + ", ".join(dict.fromkeys(map(_origin, passages))) + "\n"
    text = prefix + body
    positions = _marker_positions(text, passages, first_number)
    used = len(legend) + len(prefix) + sum(len(marker) for _, marker in positions)
    while positions:
        missing = len(passages) - len(positions)
        notice = f"{missing} uncitable passages\n" if missing else ""
        if used + len(notice) <= max_markup_chars:
            break
        used -= len(positions.pop()[1])
    else:
        return f"{len(passages)} uncitable passages\n"[:max_markup_chars] + body, []

    chunks = [notice, legend]
    delivered = []
    cursor = 0
    for index, (start, marker) in enumerate(positions):
        chunks.extend([text[cursor:start], marker])
        cursor = start
        delivered.append(
            DeliveredEvidence(
                **passages[index].model_dump(), ref=f"ev_{first_number + index}", tool_call_id=tool_call_id
            )
        )
    return "".join(chunks) + text[cursor:], delivered
