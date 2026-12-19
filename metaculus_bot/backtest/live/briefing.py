"""Gather once and give each protocol a private copy of the same provider inputs."""

import json
import shutil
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
from metaculus_bot.research.agentic.tools import materialize_cached_file
from metaculus_bot.research.agentic_gap_fill import resolution_image_views
from metaculus_bot.research.fetch_ladder.run_cache import cache_scope
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.orchestrator import Briefing
from metaculus_bot.research.production_flags import apply_production_research_flags
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.research.workspace import workspace as workspace_context

type GatherBriefing = Callable[[MetaculusQuestion], Awaitable[Briefing]]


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

    def flags(self) -> dict[str, Any]:
        return {
            "market_flags": self.market_flags,
            "nowcast": self.question_id in RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS,
            "metaculus_briefing_lines_dropped": self.metaculus_briefing_lines_dropped,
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
    return await bot._research.gather_briefing(question)


def _markets(briefing: Briefing) -> list[dict[str, Any]]:
    for provider in briefing.provider_results:
        if provider.name == "prediction_market":
            markets = provider.details.get("markets", [])
            if any("relation" in market for market in markets):
                return [market for market in markets if market["relation"].startswith("same_quantity")]
    flags = []
    header = []
    for line in briefing.research.splitlines():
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


def _exclude_metaculus_lines(research: str, question: MetaculusQuestion) -> tuple[str, list[str]]:
    protected_lines = {
        line.strip()
        for text in (question.question_text, question.resolution_criteria)
        if text
        for line in text.splitlines()
        if line.strip()
    }
    kept_lines = []
    dropped_lines = []
    for line in research.splitlines(keepends=True):
        if "metaculus" in line.casefold() and line.strip() not in protected_lines:
            dropped_lines.append(line.rstrip("\r\n"))
        else:
            kept_lines.append(line)
    return "".join(kept_lines), dropped_lines


def _filter_snapshot(snapshot: BriefingSnapshot, question: MetaculusQuestion) -> BriefingSnapshot:
    research, dropped_text = _exclude_metaculus_lines(snapshot.research, question)
    return replace(
        snapshot,
        research=research,
        metaculus_briefing_lines_dropped=snapshot.metaculus_briefing_lines_dropped + len(dropped_text),
        metaculus_briefing_dropped_text=[*snapshot.metaculus_briefing_dropped_text, *dropped_text],
    )


async def gather_and_snapshot(
    question: MetaculusQuestion, directory: Path, *, gather: GatherBriefing
) -> BriefingSnapshot:
    if (directory / "briefing.json").exists():
        return _filter_snapshot(load_snapshot(directory), question)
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
            research, dropped_text = _exclude_metaculus_lines(briefing.research, question)
            for url in briefing.resolution_source_urls:
                materialize_cached_file(url, ws)
            images = await resolution_image_views(briefing.resolution_image_urls)
            await drain_litellm_callbacks()
        finally:
            spend_owner.reset(spend)
            workspace_context.reset(token)
            await ws.aclose()
        shutil.copytree(ws.path, directory / "workspace", dirs_exist_ok=True)
    (directory / "images").mkdir(exist_ok=True)
    metadata = []
    for image in images:
        item = asdict(image)
        (directory / "images" / f"{image.image_id}.png").write_bytes(item.pop("png_bytes"))
        metadata.append(item)
    data = {
        "question_id": qid,
        "workspace_state": {
            "sources": ws.sources,
            "latest": ws.latest,
            "dates": ws.dates,
            "content_types": ws.content_types,
            "used": ws.used,
        },
        "images": metadata,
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
    data.pop("resolution_source_urls")
    data.pop("resolution_image_urls")
    return BriefingSnapshot(
        **data, images=images, workspace_dir=directory / "workspace", research=(directory / "briefing.md").read_text()
    )


def arm_workspace(snapshot: BriefingSnapshot) -> tuple[TemporaryDirectory[str], PythonWorkspace]:
    temp = TemporaryDirectory()
    path = Path(temp.name) / "workspace"
    shutil.copytree(snapshot.workspace_dir, path)
    return temp, PythonWorkspace(path, **deepcopy(snapshot.workspace_state))
