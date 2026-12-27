"""Load archived research once and give each protocol a private copy of the same provider inputs."""

import json
import re
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.constants import RESEARCH_PAGE_FILE_BYTES, RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS
from metaculus_bot.research.workspace import PythonWorkspace

_SECTION_SEPARATOR = "\n\n---\n\n"
_MARKDOWN_LINK_RE = re.compile(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)")
_URL_RE = re.compile(r"https?://[^\s)>]*[^\s)>.,;:]")
_PROVIDER_HEADERS = {
    PROVIDER_SECTION_HEADERS[name][3:]: name
    for name in ("asknews", "native_search", "gemini_search", "prediction_market", "resolution_source")
}


@dataclass(frozen=True)
class BriefingSnapshot:
    question_id: int
    research: str
    workspace_dir: Path
    workspace_state: dict[str, Any]
    images: list[ImageView]
    provider_results: list[dict[str, Any]]
    market_flags: list[dict[str, Any]]
    spend_usd: float
    unpriced_calls: dict[str, int]
    started_utc: str
    finished_utc: str
    metaculus_briefing_lines_dropped: int = 0
    metaculus_briefing_dropped_text: list[str] = field(default_factory=list)
    briefing_leak_count: int = 0
    market_rows_dropped: list[str] = field(default_factory=list)
    provider_source_hit: bool = False
    provider_source_hits: list[dict[str, str]] = field(default_factory=list)
    providers_without_source_list: list[str] = field(default_factory=list)
    gathered_date: str | None = None
    resolution_source_urls: list[str] = field(default_factory=list)
    resolution_image_urls: list[str] = field(default_factory=list)

    def flags(self) -> dict[str, Any]:
        return {
            "market_flags": self.market_flags,
            "nowcast": self.question_id in RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS,
            "metaculus_briefing_lines_dropped": self.metaculus_briefing_lines_dropped,
            "briefing_leak_count": self.briefing_leak_count,
            "provider_source_hit": self.provider_source_hit,
            "provider_source_hits": self.provider_source_hits,
            "market_rows_dropped": self.market_rows_dropped,
        }


def market_flags_from_text(research: str) -> list[dict[str, Any]]:
    flags = []
    header = []
    for line in research.splitlines():
        if not line.startswith("|"):
            header = []
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not header:
            header = [cell.lower() for cell in cells]
        elif len(cells) == len(header):
            row = dict(zip(header, cells, strict=True))
            if row.get("relation", "").startswith("same_quantity"):
                flags.append(row)
    return flags


def _protected_question_lines(question: MetaculusQuestion) -> set[str]:
    return {
        line.strip()
        for text in (question.question_text, question.resolution_criteria, question.fine_print)
        if text
        for line in text.splitlines()
        if line.strip()
    }


def _protected_urls(question: MetaculusQuestion) -> set[str]:
    return {url for line in _protected_question_lines(question) for url in _URL_RE.findall(line)}


def _unprotected_text(line: str, question: MetaculusQuestion) -> str:
    if line.strip() in _protected_question_lines(question):
        return ""
    protected = _protected_urls(question)
    return _URL_RE.sub(lambda m: "" if m[0] in protected else m[0], line)


def _source_references(section: str, details: dict[str, Any]) -> list[str]:
    references = []
    for match in _MARKDOWN_LINK_RE.finditer(section):
        references.extend((match.group("title"), match.group("url")))
    references.extend(_URL_RE.findall(section))

    def add_structured_sources(value: Any, key: str = "") -> None:
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                add_structured_sources(child_value, str(child_key).casefold())
        elif isinstance(value, list):
            for child_value in value:
                add_structured_sources(child_value, key)
        elif isinstance(value, str) and ("url" in key or "title" in key):
            references.append(value)

    add_structured_sources(details)
    return references


def _provider_sections(research: str) -> list[tuple[str | None, str]]:
    first = re.search(r"(?m)^(#{2,3}) ", research)
    if not first:
        return [(None, research)]
    level = first[1]
    sections: list[tuple[str | None, str]] = []
    if first.start():
        sections.append((None, research[: first.start()].rstrip()))
    for block in re.split(rf"\n(?={level} )", research[first.start() :]):
        heading, _, body = block.removesuffix("\n\n---\n").partition("\n")
        title = heading.removeprefix(level + " ")
        if title in ("Targeted Gap-Fill (second pass)", "Agentic Research Findings", "Provider Diagnostics"):
            return sections
        if title not in _PROVIDER_HEADERS:
            raise ValueError(f"Unknown archived research section: {title}")
        provider = _PROVIDER_HEADERS[title]
        sections.append((provider, PROVIDER_SECTION_HEADERS[provider] + "\n" + body))
    return sections


def _gate_workspace_files(workspace: PythonWorkspace, gate: LeakGate, location: str) -> None:
    source_names = {str((workspace.cwd / name).resolve()): name for name in workspace.sources}
    for path in workspace.path.rglob("*"):
        if not path.is_file():
            continue
        name = source_names.get(str(path.resolve()))
        gate.screen_file(workspace, path, name, f"{location}:workspace:{name or path.name}")


def load_snapshot(directory: Path) -> BriefingSnapshot:
    data = json.loads((directory / "briefing.json").read_text())
    images = []
    for item in data.pop("images"):
        item["parent_page_urls"] = tuple(item["parent_page_urls"])
        if item["crop"] is not None:
            item["crop"] = tuple(item["crop"])
        images.append(ImageView(**item, png_bytes=(directory / "images" / f"{item['image_id']}.png").read_bytes()))
    return BriefingSnapshot(
        **data,
        images=images,
        workspace_dir=directory / "workspace",
        research=(directory / "briefing.md").read_bytes().decode("utf-8"),
    )


def arm_workspace(
    snapshot: BriefingSnapshot, *, gate: LeakGate | None = None
) -> tuple[TemporaryDirectory[str], PythonWorkspace]:
    temp = TemporaryDirectory()
    path = Path(temp.name) / "workspace"
    shutil.copytree(snapshot.workspace_dir, path)
    # The leak gate reads every saved text file whole, on the event loop, so a bulk file would stall the run.
    workspace = PythonWorkspace(path, **deepcopy(snapshot.workspace_state), max_file_bytes=RESEARCH_PAGE_FILE_BYTES)
    if gate:
        _gate_workspace_files(workspace, gate, "session")
    return temp, workspace
