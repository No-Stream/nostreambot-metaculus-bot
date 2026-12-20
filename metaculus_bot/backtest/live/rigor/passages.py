import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from metaculus_bot.backtest.live.rigor.schemas import INTERNAL_TOOL_NAMES
from metaculus_bot.backtest.live.rigor.types import DeliveredEvidence, EvidencePassage
from metaculus_bot.backtest.live.search import search_result_headers
from metaculus_bot.constants import (
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_MIN_WORD_CHARS,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS,
    RESEARCH_PROTOCOL_BENCH_EVIDENCE_SHORT_LABEL_WORD_CHARS,
    RESEARCH_PROTOCOL_BENCH_FETCH_MIN_CHARS,
)
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.image_leads import _IMAGE_LEAD_LINE_PREFIX

UNTIERED_METHODS = frozenset({"local_navigation", "internal", "blocked", "error"})
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\)\]]+")
_URL_TRAILING_PUNCT = ".,;:)]}>\"'"
_TRACKER_PARAM_PREFIXES = ("utm_",)
_TRACKER_PARAM_NAMES = frozenset({"gclid", "fbclid", "mc_cid", "mc_eid", "ref", "ref_src", "igshid", "spm"})
_METHOD_TO_TIER: dict[str, str] = {
    "document": "fetched",
    "download": "fetched",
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


_LOADING_SECTION = re.compile(
    r"^(?:[^\n.\d]{1,80}\.?\n)?(?:Cargando|Loading)(?:…|\.\.\.)$", re.MULTILINE | re.IGNORECASE
)
_NAVIGATION_LINE = re.compile(
    r"(?:[^\W\d_]{1,30}(?:\s+[^\W\d_]{1,30}){0,3}|"
    r"(?:An official website of the United States|Federal government websites often end|"
    r"The https:// ensures|A \.gov website belongs|A lock .* or https:// means).*|"
    r"[-* ]*\[.*?\]\(.*?\))",
    re.IGNORECASE,
)


def _substantive_fetch(url: str, outcome: ToolOutcome) -> bool:
    if outcome.method == "download":
        return bool(outcome.local_file)
    body = outcome.content_markdown
    if outcome.method == "derived_api":
        # A route-specific payload can come from a different page loaded during rendering.
        lead, _, data = body.partition("\n\n")
        for endpoint in _iter_normalized_urls(lead):
            path = urlsplit(endpoint).path
            if path.endswith("/_payload.json") and path.removesuffix("/_payload.json") != urlsplit(url).path:
                return False
        if data:
            body = data
    body = _LOADING_SECTION.sub("", body)
    chars = sum(
        len("".join(line.split())) for line in body.splitlines() if not _NAVIGATION_LINE.fullmatch(line.strip())
    )
    return chars >= RESEARCH_PROTOCOL_BENCH_FETCH_MIN_CHARS


def tier_updates(tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome) -> dict[str, str]:
    if tool_name in INTERNAL_TOOL_NAMES or outcome.status != "ok":
        return {}
    tier = method_to_tier(outcome.method)
    if tier is None:
        return {}
    if tier == "fetched":
        requested = arguments.get("url")
        if tool_name not in {"fetch", "read_document"} or not isinstance(requested, str):
            return {}
        url = normalize_url(requested)
        return {url: tier} if url and _substantive_fetch(url, outcome) else {}
    return dict.fromkeys(_surfaced_urls(arguments, outcome), tier)


def _normalize_lines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def passages_for(
    tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome, *, workspace_sources: dict[str, str]
) -> list[EvidencePassage]:
    method = outcome.method
    if outcome.status != "ok" or method in UNTIERED_METHODS or not method_to_tier(method):
        return []
    body = _normalize_lines(outcome.content_markdown)
    if method in ("search", "news"):
        return [
            EvidencePassage(
                source_url=url,
                text=text,
                retrieval_method=method,
                content_origin="provider_summary",
                source_start_char=start,
                source_end_char=start + len(text),
            )
            for offset, section, url in _search_segments(body, outcome)
            for start, text in _content_segments(section, offset)
        ]
    if method == "known_api" and outcome.sourced_texts:
        segments: list[EvidencePassage] = []
        cursor = 0
        for sourced_text in outcome.sourced_texts:
            start = body.find(sourced_text.text, cursor)
            if start < 0:
                continue
            cursor = start + len(sourced_text.text)
            segments.extend(
                EvidencePassage(
                    source_url=sourced_text.source_url,
                    text=text,
                    retrieval_method=method,
                    content_origin="structured_data",
                    source_start_char=segment_start,
                    source_end_char=segment_start + len(text),
                )
                for segment_start, text in _content_segments(sourced_text.text, start)
            )
        return segments

    sources: dict[str, str] = {}
    code = ""
    if tool_name == "run_python":
        inputs = arguments.get("input_files")
        if not inputs or any(name not in workspace_sources for name in inputs):
            return []
        sources = {name: workspace_sources[name] for name in inputs}
        url = sources[inputs[0]]
        code = arguments["code"]
        origin = "structured_data"
    elif method == "known_api" and outcome.sourced_texts:
        url = outcome.sourced_texts[0].source_url
        origin = "structured_data"
    else:
        url = arguments.get("url")
        origin = "generated_answer" if method == "document" else "source_text"
    if not url:
        return []
    return [
        EvidencePassage(
            source_url=url,
            text=text,
            retrieval_method=method,
            content_origin=origin,
            input_sources=sources,
            code=code,
            clipped=bool(sources) and outcome.truncated,
            source_start_char=start,
            source_end_char=start + len(text),
        )
        for start, text in _content_segments(body, 0, page=not sources and method != "known_api")
    ]


def _search_segments(body: str, outcome: ToolOutcome) -> Iterator[tuple[int, str, str]]:
    urls = {item.source_url for item in outcome.sourced_texts}
    headers = list(search_result_headers(body))
    for index, header in enumerate(headers):
        url = header[1]
        if url not in urls:
            continue
        end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
        section = body[header.end() : end]
        content = re.match(r"\n(?:Published: .*\n)?(?:Highlights:\n|Summary: )", section)
        if content:
            start = header.end() + content.end()
            yield start, body[start:end], url


def _heading(line: str) -> bool:
    return bool(re.match(r"(?:[-*]|\d+\.)?\s*#{1,6}\s", line.lstrip()))


def _sentence_passages(line: str) -> list[str]:
    passages: list[str] = []
    start = 0
    cap = RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
    while len(line) - start > cap:
        limit = start + cap
        window = line[start:limit]
        for pattern in (r"\n\n", r"\n", r"(?<=[.!?])\s+", r"\s+"):
            boundary = max((match.end() for match in re.finditer(pattern, window)), default=0)
            if boundary and window[:boundary].strip():
                end = start + boundary
                break
        else:
            end = limit
            while end < len(line) and not line[end].isspace():
                end += 1
        passages.append(line[start:end])
        start = end
    if start < len(line):
        passages.append(line[start:])
    return passages


def _content_segments(body: str, offset: int, *, page: bool = False) -> Iterator[tuple[int, str]]:
    pending: tuple[int, str] | None = None
    for start, segment in _paragraphs(body, search=offset != 0, page=page):
        cursor = start
        for chunk in _sentence_passages(segment):
            content = re.sub(r"(?m)^[^\w\n]*(?:\d+|[a-zA-Z]|[IVXLCDM]+|[ivxlcdm]+)[.)](?=\s|$)", "", chunk)
            word_chars = sum(map(str.isalnum, content))
            end = cursor + len(chunk)
            usable = word_chars >= RESEARCH_PROTOCOL_BENCH_EVIDENCE_MIN_WORD_CHARS
            if pending:
                previous, text = pending
                gap = body[previous + len(text) : cursor]
                if (
                    not gap.strip()
                    and end - previous <= RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
                    and (usable or content.strip().isnumeric())
                ):
                    usable = True
                    cursor = previous
                else:
                    yield offset + previous, text
                pending = None
            if usable:
                if word_chars < RESEARCH_PROTOCOL_BENCH_EVIDENCE_SHORT_LABEL_WORD_CHARS and not any(
                    c.isdigit() for c in content
                ):
                    pending = cursor, body[cursor:end]
                else:
                    yield offset + cursor, body[cursor:end]
            cursor = end
    if pending:
        yield offset + pending[0], pending[1]


def _paragraphs(body: str, *, search: bool, page: bool) -> Iterator[tuple[int, str]]:
    prefixes = (
        "[Partial document read:",
        "Navigation only;",
        "Archive members ",
        "Sheets ",
        "Document: ",
        "Most relevant passages for:",
        _IMAGE_LEAD_LINE_PREFIX,
    )
    start = end = 0
    pending_heading = False
    for line in [*body.splitlines(keepends=True), ""]:
        stripped = line.strip()
        heading = _heading(line)
        bullet = search and line.startswith("- ")
        # An overlong heading stays visible as metadata, with no markers in its interior.
        long_heading = heading and len(line.rstrip("\n")) > RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS
        excluded = long_heading or stripped.startswith("[truncated at ") or (page and stripped.startswith(prefixes))
        blank = not stripped and not pending_heading
        if heading or bullet or excluded or blank or not line:
            segment = body[start:end].rstrip("\n")
            if segment.strip():
                yield start, segment
            start = end + (2 if bullet and not heading else 0)
        end += len(line)
        if excluded or blank:
            start = end
        if stripped:
            pending_heading = heading and not excluded


def _origin(passage: EvidencePassage) -> str:
    if passage.retrieval_method == "run_python":
        return "computed"
    return {
        "source_text": "page text",
        "provider_summary": "search snippet",
        "generated_answer": "generated reader answer",
        "structured_data": "structured data",
    }[passage.content_origin]


def _computed_header(passage: EvidencePassage, available: int) -> tuple[str, bool]:
    code = passage.code
    suffix = f"\nInput files: {', '.join(passage.input_sources)}\nOutput:\n"
    prefix = f"Code:\n{code}{suffix}"
    if len(prefix) <= available:
        return prefix, False

    marker = f"\n[code truncated at {len(code)} of {len(code)} chars]"
    shown = available - len("Code:\n") - len(marker) - len(suffix)
    if shown < 0:
        prefix = "[code and input list omitted]\nOutput:\n"
    else:
        prefix = f"Code:\n{code[:shown]}\n[code truncated at {shown} of {len(code)} chars]{suffix}"
    return prefix, True


def _marker_positions(text: str, passages: list[EvidencePassage], first_number: int) -> list[tuple[int, int, str]]:
    positions: list[tuple[int, int, str]] = []
    truncation = re.search(r"(?m)^\[truncated at \d+ chars\]$", text)
    limit = truncation.start() if truncation else len(text)
    for index, passage in enumerate(passages):
        start, end = passage.source_start_char, passage.source_end_char
        if start is None or end is None or end > limit or text[start:end] != passage.text:
            continue
        separator = "\n" if _heading(passage.text) else " "
        positions.append((index, start, f"[ev_{first_number + len(positions)}]{separator}"))
    return positions


def _search_result_notice(
    body: str,
    candidate_positions: list[tuple[int, int, str]],
    marked_positions: list[tuple[int, int, str]],
) -> str:
    headers = list(search_result_headers(body))
    if not headers:
        return ""
    reasons: dict[str, int] = {}
    for index, header in enumerate(headers):
        start = header.start()
        end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
        if any(start <= position < end for _, position, _ in marked_positions):
            continue
        if any(start <= position < end for _, position, _ in candidate_positions):
            reason = "evidence markup limit"
        elif re.search(r"\[truncated at \d+ chars\]$", body[start:end]):
            reason = "tool result was truncated"
        elif header[1] is None:
            reason = "source URL missing"
        elif any(line.startswith("- ") for line in body[start:end].splitlines()):
            reason = "no citable highlight was available"
        else:
            reason = "no highlights were returned"
        reasons[reason] = reasons.get(reason, 0) + 1
    return "".join(f"{count} uncitable search results ({reason})\n" for reason, count in reasons.items())


def mark_passages(
    body: str,
    passages: list[EvidencePassage],
    *,
    first_number: int,
    max_markup_chars: int,
    tool_call_id: str,
    tool_name: str = "",
) -> tuple[str, list[DeliveredEvidence]]:
    body = _normalize_lines(body)
    if not passages:
        notice = _search_result_notice(body, [], []) if tool_name == "search_web" else ""
        return notice[:max_markup_chars] + body, []
    legend = "Evidence: " + ", ".join(dict.fromkeys(map(_origin, passages))) + "\n"
    candidates = _marker_positions(body, passages, first_number)
    positions = candidates.copy()
    used = len(legend) + sum(len(marker) for _, _, marker in positions)
    prefix = ""
    code_clipped = False
    while True:
        if tool_name == "search_web":
            notice = _search_result_notice(body, candidates, positions)
        else:
            missing = len(candidates) - len(positions)
            notice = f"{missing} uncitable passages (evidence markup limit)\n" if missing else ""
            if unmatched := len(passages) - len(candidates):
                notice += f"{unmatched} uncitable passages (no matching text in delivered result)\n"
        if not positions:
            return notice[:max_markup_chars] + body, []
        available = max_markup_chars - used - len(notice)
        if passages[0].retrieval_method == "run_python":
            prefix, code_clipped = _computed_header(passages[0], available)
        if len(prefix) <= available:
            break
        used -= len(positions.pop()[2])

    chunks = [notice, legend, prefix]
    delivered = []
    cursor = 0
    for passage_index, start, marker in positions:
        chunks.extend([body[cursor:start], marker])
        cursor = start
        passage = passages[passage_index]
        if code_clipped:
            passage = passage.model_copy(update={"clipped": True})
        delivered.append(
            DeliveredEvidence(
                **passage.model_dump(),
                ref=f"ev_{first_number + len(delivered)}",
                tool_call_id=tool_call_id,
            )
        )
    return "".join(chunks) + body[cursor:], delivered
