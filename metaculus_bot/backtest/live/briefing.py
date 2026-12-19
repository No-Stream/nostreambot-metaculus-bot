"""Gather once and give each protocol a private copy of the same provider inputs."""

import json
import re
import shutil
from collections import Counter
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.backtest.experiments.research_protocol import BRIEFING_ARM
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.constants import RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS
from metaculus_bot.credit_telemetry import drain_litellm_callbacks, owner_spend_usd, spend_owner
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.llm_configs import (
    DISAGREEMENT_ANALYZER_LLM,
    OPUS_FORECASTER,
    PARSER_LLM,
    RESEARCHER_LLM,
    STACKER_LLM,
    SUMMARIZER_LLM,
)
from metaculus_bot.prompts import MARKET_SNAPSHOT_SECTION_HEADER
from metaculus_bot.research.agentic.tools import materialize_cached_file
from metaculus_bot.research.agentic_gap_fill import resolution_image_views
from metaculus_bot.research.fetch_ladder.run_cache import cache_scope
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.orchestrator import Briefing
from metaculus_bot.research.production_flags import apply_production_research_flags
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.research.workspace import workspace as workspace_context

type GatherBriefing = Callable[[MetaculusQuestion], Awaitable[Briefing]]

_SECTION_SEPARATOR = "\n\n---\n\n"
_MARKDOWN_LINK_RE = re.compile(r"\[(?P<title>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)")
_URL_RE = re.compile(r"https?://[^\s)>]+")
_PROVIDER_HEADERS = {header: name for name, header in PROVIDER_SECTION_HEADERS.items()}
_PROVIDER_HEADERS["## Targeted Gap-Fill"] = "targeted_gap_fill"
_PROVIDER_HEADER_RE = re.compile(r"(?m)^(" + "|".join(map(re.escape, _PROVIDER_HEADERS)) + r")$")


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
        }


async def production_gather(question: MetaculusQuestion) -> Briefing:
    bot = TemplateForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        aggregation_strategy=AggregationStrategy.MEAN,
        is_benchmarking=False,
        max_questions_per_run=None,
        llms={
            "forecasters": [OPUS_FORECASTER],
            "stacker": STACKER_LLM,
            "analyzer": DISAGREEMENT_ANALYZER_LLM,
            "summarizer": SUMMARIZER_LLM,
            "parser": PARSER_LLM,
            "researcher": RESEARCHER_LLM,
        },
    )
    bot._research.suppress_outside_venue_market_odds = True
    return await bot._research.gather_briefing(question)


def _markets(briefing: Briefing) -> list[dict[str, Any]]:
    for provider in briefing.provider_results:
        if provider.name == "prediction_market":
            markets = provider.details.get("markets", [])
            if any("relation" in market for market in markets):
                return [market for market in markets if market["relation"].startswith("same_quantity")]
    return market_flags_from_text(briefing.research)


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
        for text in (question.question_text, question.resolution_criteria)
        if text
        for line in text.splitlines()
        if line.strip()
    }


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
    matches = list(_PROVIDER_HEADER_RE.finditer(research))
    if not matches:
        return [(None, research)]
    sections: list[tuple[str | None, str]] = [(None, research[: matches[0].start()])] if matches[0].start() else []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(research)
        section = research[match.start() : end]
        if index + 1 < len(matches):
            section = section.removesuffix(_SECTION_SEPARATOR)
        sections.append((_PROVIDER_HEADERS[match.group(0)], section))
    return sections


def _gate_briefing_research(
    research: str,
    question: MetaculusQuestion,
    gate: LeakGate,
    provider_details: dict[str, dict[str, Any]],
) -> tuple[str, list[str], list[dict[str, str]], list[str]]:
    kept_sections = []
    dropped_text = []
    source_hits = []
    providers_without_source_list = []
    protected = _protected_question_lines(question)
    for provider, section in _provider_sections(research):
        if section.startswith(MARKET_SNAPSHOT_SECTION_HEADER):
            kept_sections.append(section)
            continue
        if provider is not None:
            sources = _source_references(section, provider_details.get(provider, {}))
            if not sources:
                providers_without_source_list.append(provider)
            for source in sources:
                if rule := gate.rule(source):
                    gate.drop(rule, f"briefing:{provider}:source", section)
                    source_hits.append({"provider": provider, "rule": rule, "source": source})
                    break
            else:
                filtered = gate.lines(section, f"briefing:{provider}", protected)
                if filtered != section:
                    dropped_text.extend(_removed_lines(section, filtered))
                kept_sections.append(filtered)
        else:
            filtered = gate.lines(section, "briefing:other", protected)
            if filtered != section:
                dropped_text.extend(_removed_lines(section, filtered))
            kept_sections.append(filtered)
    return _SECTION_SEPARATOR.join(kept_sections), dropped_text, source_hits, providers_without_source_list


def _removed_lines(original: str, filtered: str) -> list[str]:
    retained = Counter(filtered.splitlines())
    removed = []
    for line in original.splitlines():
        if retained[line]:
            retained[line] -= 1
        else:
            removed.append(line)
    return removed


def _gate_workspace_files(workspace: PythonWorkspace, gate: LeakGate, location: str) -> None:
    source_names = {str((workspace.cwd / name).resolve()): name for name in workspace.sources}
    for path in workspace.path.rglob("*"):
        if not path.is_file():
            continue
        name = source_names.get(str(path.resolve()))
        gate.screen_file(workspace, path, name, f"{location}:workspace:{name or path.name}")


def _workspace_state(workspace: PythonWorkspace) -> dict[str, Any]:
    return {
        "sources": workspace.sources,
        "latest": workspace.latest,
        "dates": workspace.dates,
        "content_types": workspace.content_types,
        "used": workspace.used,
    }


def _filter_snapshot(snapshot: BriefingSnapshot, question: MetaculusQuestion, gate: LeakGate) -> BriefingSnapshot:
    research, dropped_text, source_hits, providers_without_source_list = _gate_briefing_research(
        snapshot.research,
        question,
        gate,
        {row["name"]: row.get("details", {}) for row in snapshot.provider_results},
    )
    images = gate.images(snapshot.images, "briefing")
    source_hits = [*snapshot.provider_source_hits, *source_hits]
    line_drops = list(dict.fromkeys([*snapshot.metaculus_briefing_dropped_text, *dropped_text]))
    return replace(
        snapshot,
        research=research,
        metaculus_briefing_lines_dropped=max(snapshot.metaculus_briefing_lines_dropped, len(line_drops)),
        metaculus_briefing_dropped_text=line_drops,
        briefing_leak_count=snapshot.briefing_leak_count + gate.count,
        provider_source_hit=snapshot.provider_source_hit or bool(source_hits),
        provider_source_hits=source_hits,
        providers_without_source_list=sorted(set(providers_without_source_list)),
        images=images,
    )


def _save_images(directory: Path, images: list[ImageView]) -> list[dict[str, Any]]:
    (directory / "images").mkdir(exist_ok=True)
    metadata = []
    for image in images:
        item = asdict(image)
        (directory / "images" / f"{image.image_id}.png").write_bytes(item.pop("png_bytes"))
        metadata.append(item)
    return metadata


async def gather_and_snapshot(
    question: MetaculusQuestion, directory: Path, *, gather: GatherBriefing
) -> BriefingSnapshot:
    gate = LeakGate(question.question_text, directory)
    if (directory / "briefing.json").exists():
        return _filter_snapshot(load_snapshot(directory), question, gate)
    qid = question.id_of_question
    if qid is None:
        raise ValueError("Missing question ID")
    apply_production_research_flags()
    started = datetime.now(UTC).isoformat()
    owner = f"{qid}:{BRIEFING_ARM}"
    initial = owner_spend_usd(owner)
    with cache_scope(), TemporaryDirectory() as tmp:
        ws = PythonWorkspace(Path(tmp) / "workspace")
        token = workspace_context.set(ws)
        spend = spend_owner.set(owner)
        try:
            briefing = await gather(question)
            research, dropped_text, source_hits, providers_without_source_list = _gate_briefing_research(
                briefing.research, question, gate, {result.name: result.details for result in briefing.provider_results}
            )
            for url in briefing.resolution_source_urls:
                materialize_cached_file(url, ws)
            _gate_workspace_files(ws, gate, "briefing")
            images = gate.images(await resolution_image_views(briefing.resolution_image_urls), "briefing")
            await drain_litellm_callbacks()
        finally:
            spend_owner.reset(spend)
            workspace_context.reset(token)
            await ws.aclose()
        shutil.copytree(ws.path, directory / "workspace", dirs_exist_ok=True)
    data = {
        "question_id": qid,
        "workspace_state": _workspace_state(ws),
        "images": _save_images(directory, images),
        "provider_results": [asdict(r) for r in briefing.provider_results],
        "market_flags": _markets(briefing),
        "resolution_source_urls": briefing.resolution_source_urls,
        "resolution_image_urls": briefing.resolution_image_urls,
        "spend_usd": owner_spend_usd(owner) - initial,
        "unpriced_calls": {
            "asknews": sum(r.name == "asknews" for r in briefing.provider_results),
            "gemini": sum(r.details.get("counts", {}).get("url_context_reads", 0) for r in briefing.provider_results),
        },
        "metaculus_briefing_lines_dropped": len(dropped_text),
        "metaculus_briefing_dropped_text": dropped_text,
        "briefing_leak_count": gate.count,
        "provider_source_hit": bool(source_hits),
        "provider_source_hits": source_hits,
        "providers_without_source_list": sorted(set(providers_without_source_list)),
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    (directory / "briefing.md").write_text(research)
    (directory / "briefing.json").write_text(json.dumps(data, indent=2))
    return load_snapshot(directory)


def load_snapshot(directory: Path) -> BriefingSnapshot:
    data = json.loads((directory / "briefing.json").read_text())
    images = []
    for item in data.pop("images"):
        item["parent_page_urls"] = tuple(item["parent_page_urls"])
        if item["crop"] is not None:
            item["crop"] = tuple(item["crop"])
        images.append(ImageView(**item, png_bytes=(directory / "images" / f"{item['image_id']}.png").read_bytes()))
    return BriefingSnapshot(
        **data, images=images, workspace_dir=directory / "workspace", research=(directory / "briefing.md").read_text()
    )


def arm_workspace(
    snapshot: BriefingSnapshot, *, gate: LeakGate | None = None
) -> tuple[TemporaryDirectory[str], PythonWorkspace]:
    temp = TemporaryDirectory()
    path = Path(temp.name) / "workspace"
    shutil.copytree(snapshot.workspace_dir, path)
    workspace = PythonWorkspace(path, **deepcopy(snapshot.workspace_state))
    if gate:
        _gate_workspace_files(workspace, gate, "session")
    return temp, workspace
