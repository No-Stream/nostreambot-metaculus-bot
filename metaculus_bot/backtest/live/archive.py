"""Reconstruct provider inputs from a logged production briefing."""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live.briefing import (
    _SECTION_SEPARATOR,
    BriefingSnapshot,
    _protected_urls,
    _provider_sections,
    _source_references,
    _unprotected_text,
    market_flags_from_text,
)
from metaculus_bot.backtest.live.leak_gate import LeakGate


def _archive_record(question: MetaculusQuestion, archive_dir: Path, qid: int) -> dict[str, Any]:
    # Only the archive's precedence winner carries the source class.
    path = archive_dir.parent / "latest" / f"{qid}.json"
    if not path.is_file():
        raise ValueError(f"No archived artifact for question {qid}")
    record = json.loads(path.read_text())
    if record.get("source") != "artifact" or not (record.get("research_text") or "").strip():
        raise ValueError(f"No archived artifact with research text for question {qid}")
    post_id = record["post_id"] if "post_id" in record else record["on_post"]
    if int(post_id) != question.id_of_post:
        raise ValueError(f"Archive post {post_id} does not match question {qid}")
    timestamp = datetime.fromisoformat(record["timestamp"])
    if record.get("run_mode") != "tournament" or question.close_time is None or timestamp >= question.close_time:
        raise ValueError(f"Expected tournament research before close for {qid}")
    return record


@dataclass
class _Filtered:
    research: str = ""
    urls: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    hits: list[dict[str, str]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    markets: list[str] = field(default_factory=list)


def _filter_lines(
    section: str, question: MetaculusQuestion, gate: LeakGate, provider: str, *, dropped: list[str]
) -> str:
    lines = []
    for line in section.split("\n"):
        if rule := gate.line_rule(_unprotected_text(line, question)):
            gate.drop(rule, f"briefing:{provider}", line)
            dropped.append(line)
        else:
            lines.append(line)
    return "\n".join(lines)


def _filter_sections(
    question: MetaculusQuestion, gate: LeakGate, record: dict[str, Any], sections: list[tuple[str | None, str]]
) -> _Filtered:
    result = _Filtered()
    details = {r["name"]: r.get("details", {}) for r in record.get("provider_results", [])}
    kept = []
    for provider, section in sections:
        if provider is None:
            raise ValueError(f"Expected archived provider heading for {question.id_of_question}")
        if provider == "prediction_market":
            filtered, removed = gate.market_rows(
                section, "briefing:prediction_market", {}, lambda line: _unprotected_text(line, question)
            )
            result.markets.extend(removed)
            kept.append(filtered)
            continue
        sources = _source_references(section, details.get(provider, {}))
        if not sources:
            result.missing.append(provider)
        for source in sources:
            if source not in _protected_urls(question) and (rule := gate.rule(source)):
                gate.drop(rule, f"briefing:{provider}:source", section)
                result.hits.append({"provider": provider, "rule": rule, "source": source})
                break
        else:
            filtered = _filter_lines(section, question, gate, provider, dropped=result.dropped)
            kept.append(filtered)
            if provider == "resolution_source":
                result.urls.extend(re.findall(r"^#{3,4} (https?://\S+)", filtered, re.MULTILINE))
    result.research = _SECTION_SEPARATOR.join(kept)
    return result


def build_archive(question: MetaculusQuestion, directory: Path, archive_dir: Path) -> BriefingSnapshot:
    qid = question.id_of_question
    if qid is None:
        raise ValueError("Missing question ID")
    record = _archive_record(question, archive_dir, qid)
    timestamp = datetime.fromisoformat(record["timestamp"])
    gathered_date = timestamp.date().isoformat()
    gate = LeakGate(question.question_text, directory)
    sections = _provider_sections(record["research_text"])
    flags = [
        flag
        for provider, section in sections
        if provider == "prediction_market"
        for flag in market_flags_from_text(section)
    ]
    filtered = _filter_sections(question, gate, record, sections)
    text = (
        f"Gathered on {gathered_date}. This briefing reflects what was known on that date, so treat later changes "
        "you find as updates rather than errors in the briefing. No workspace files or images were archived.\n\n"
    )
    return BriefingSnapshot(
        question_id=qid,
        research=text + filtered.research,
        workspace_dir=directory / "workspace",
        workspace_state={"sources": {}, "latest": {}, "dates": {}, "content_types": {}, "used": 0},
        images=[],
        provider_results=record.get("provider_results", []),
        market_flags=flags,
        spend_usd=0.0,
        unpriced_calls={},
        started_utc=record["timestamp"],
        finished_utc=record["timestamp"],
        gathered_date=gathered_date,
        resolution_source_urls=filtered.urls,
        briefing_leak_count=gate.count,
        metaculus_briefing_lines_dropped=len(filtered.dropped),
        metaculus_briefing_dropped_text=filtered.dropped,
        provider_source_hit=bool(filtered.hits),
        provider_source_hits=filtered.hits,
        providers_without_source_list=filtered.missing,
        market_rows_dropped=filtered.markets,
    )
