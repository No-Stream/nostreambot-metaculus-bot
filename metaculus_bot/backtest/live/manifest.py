"""Freeze unresolved questions as fetched for prospective forecasts."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from forecasting_tools import MultipleChoiceQuestion
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.manifest import (
    Manifest,
    ManifestQuestion,
    QuestionFetch,
    _question_type,
    assign_event_keys,
    fetch_question,
    rebuild_question,
)
from metaculus_bot.backtest.reply_scoring import read_jsonl
from metaculus_bot.constants import PLATFORM_METACULUS
from metaculus_bot.performance_analysis.id_mapping import record_platform


def post_id_for_question(question_id: int, archive_dir: Path) -> int:
    records = read_jsonl(archive_dir / f"{question_id}.jsonl")
    newest = max(records, key=lambda record: datetime.fromisoformat(record["timestamp"]))
    if record_platform(newest) != PLATFORM_METACULUS:
        raise ValueError(f"question {question_id} is not a Metaculus archive")
    return int(newest["post_id"] if "post_id" in newest else newest["on_post"])


def fetch_matching_question(post_id: int, question_id: int, fetch: QuestionFetch) -> MetaculusQuestion:
    fetched = fetch(post_id, question_id)
    questions = fetched if isinstance(fetched, list) else [fetched]
    matches = [question for question in questions if question.id_of_question == question_id]
    if len(matches) != 1:
        raise ValueError(f"post {post_id} did not contain exactly one question {question_id}")
    return matches[0]


def build_prospective_manifest(
    question_ids: Sequence[int], *, archive_dir: Path, fetch: QuestionFetch = fetch_question, now: datetime
) -> Manifest:
    if now.utcoffset() is None:
        raise ValueError("run time must include a timezone")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("duplicate question ids in prospective manifest")
    timestamp = now.astimezone(UTC).isoformat()
    entries = []
    for qid in question_ids:
        post_id = post_id_for_question(qid, archive_dir)
        question = fetch_matching_question(post_id, qid, fetch)
        if question.resolution_string is not None:
            raise ValueError(f"question {qid} already has resolution {question.resolution_string!r}")
        title = question.question_text
        entries.append(
            ManifestQuestion(
                question_id=qid,
                post_id=post_id,
                qtype=_question_type(question),
                title=title,
                event_key=assign_event_keys({qid: title}, None)[qid],
                archive_timestamp=timestamp,
                after_release=True,
                n_options=len(question.options) if isinstance(question, MultipleChoiceQuestion) else None,
                resolution_raw="",
                resolution_parsed=None,
                api_resolution_string=None,
                resolution_criteria=question.resolution_criteria or "",
                fine_print=question.fine_print or "",
                question_json=question.to_json(),
                research_sha256="",
                research_chars=0,
                production_forecast={},
                production_spot_peer_score=None,
            )
        )
    return Manifest(
        created_utc=timestamp,
        perf_json="",
        archive_dir=str(archive_dir),
        leak_cutoff_date="",
        newest_model_release_date="",
        questions=entries,
    )


def live_question(entry: ManifestQuestion) -> MetaculusQuestion:
    return rebuild_question(entry)
