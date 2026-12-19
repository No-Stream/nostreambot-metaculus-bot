"""Reconstruct provider inputs from a logged production briefing."""

import re
from datetime import datetime
from pathlib import Path

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live.briefing import BriefingSnapshot, _removed_lines, market_flags_from_text
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.backtest.reply_scoring import read_jsonl
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS


def _provider_sections(text: str) -> list[tuple[str, str]]:
    headers = {
        PROVIDER_SECTION_HEADERS[name].removeprefix("## "): name
        for name in ("asknews", "native_search", "gemini_search", "prediction_market", "resolution_source")
    }
    level = text.partition(" ")[0]
    if level not in ("##", "###"):
        raise ValueError(f"Expected archived provider heading, got {text.splitlines()[0]!r}")
    sections = []
    # Inside gap-fill, even same-level headings can belong to the generated answer.
    for block in re.split(rf"\n\n---\n\n(?={level} )", text):
        for section in re.split(rf"\n(?={level} )", block):
            heading = section.partition("\n")[0].removeprefix(level + " ")
            if heading in ("Targeted Gap-Fill (second pass)", "Agentic Research Findings", "Provider Diagnostics"):
                break
            if heading not in headers:
                raise ValueError(f"Unknown archived research section: {heading}")
            sections.append((headers[heading], section))
    return sections


def build_archive(question: MetaculusQuestion, directory: Path, archive_dir: Path) -> BriefingSnapshot:
    qid = question.id_of_question
    if qid is None:
        raise ValueError("Missing question ID")
    records = read_jsonl(archive_dir / f"{qid}.jsonl")
    candidates = [row for row in records if (row.get("research_text") or "").strip()]
    if not candidates:
        raise ValueError(f"No archived research text for question {qid}")
    record = max(candidates, key=lambda row: datetime.fromisoformat(row["timestamp"]))
    post_id = record["post_id"] if "post_id" in record else record["on_post"]
    if int(post_id) != question.id_of_post:
        raise ValueError(f"Archive post {post_id} does not match question {qid}")
    sections = _provider_sections(record["research_text"])
    gathered_date = datetime.fromisoformat(record["timestamp"]).date().isoformat()
    text = f"Gathered on {gathered_date}. No workspace files or images were archived.\n\n"
    text += "\n\n---\n\n".join(section for _, section in sections)
    gate = LeakGate(question.question_text, directory)
    filtered = gate.lines(text, "briefing:archive")
    dropped = _removed_lines(text, filtered)
    return BriefingSnapshot(
        question_id=qid,
        research=filtered,
        workspace_dir=directory / "workspace",
        workspace_state={"sources": {}, "latest": {}, "dates": {}, "content_types": {}, "used": 0},
        images=[],
        provider_results=record.get("provider_results", []),
        market_flags=[
            flag
            for name, section in sections
            if name == "prediction_market"
            for flag in market_flags_from_text(section)
        ],
        spend_usd=0.0,
        unpriced_calls={},
        started_utc=record["timestamp"],
        finished_utc=record["timestamp"],
        gathered_date=gathered_date,
        resolution_source_urls=[
            url
            for name, section in sections
            if name == "resolution_source"
            for url in re.findall(r"^#{3,4} (https?://\S+)", section, re.MULTILINE)
        ],
        briefing_leak_count=gate.count,
        metaculus_briefing_lines_dropped=len(dropped),
        metaculus_briefing_dropped_text=dropped,
    )
