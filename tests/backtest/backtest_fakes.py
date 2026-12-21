"""Small, deterministic inputs for cross-pollination manifest tests."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import httpx
import openai
import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DiscreteQuestion, MetaculusQuestion

from metaculus_bot import prompts
from metaculus_bot.backtest.experiments.cross_pollination import UPDATE_ROUND_MARKER
from metaculus_bot.backtest.model_call import BenchReply, ModelReply
from metaculus_bot.backtest.models import BacktestModel, model_by_label
from metaculus_bot.credit_telemetry import TokenCounts
from metaculus_bot.numeric.config import STANDARD_PERCENTILES

_LEGACY_SOURCE_LABEL_BULLET = """\
               • `[unverified attribution]` marks a claim whose tag named no outlet, or one the research pipeline
                 could not match against its own retrieval record, so the tag and its tier were removed. The claim itself may still
                 be correct: treat it as untiered, unattributed evidence rather than as a named outlet's authority,
                 and not as a low tier either.
"""


def restore_legacy_forecast_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the forecast prompt as it stood when the legacy fixture's prompt digests were recorded."""
    current = re.compile(
        r"^ *• `\[source name not auto-matched\].*?(?=^ *• Weigh motivation)", re.MULTILINE | re.DOTALL
    )
    ladder, replaced = current.subn(_LEGACY_SOURCE_LABEL_BULLET, prompts._SOURCE_PROVENANCE_LADDER)
    assert replaced == 1
    monkeypatch.setattr(prompts, "_SOURCE_PROVENANCE_LADDER", ladder)


class BatchRequestBody(TypedDict):
    messages: list[dict[str, Any]]
    max_tokens: int
    reasoning: dict[str, str]
    session_id: str


class BatchRequest(TypedDict):
    custom_id: str
    body: BatchRequestBody


class BatchProvider(TypedDict):
    only: list[str]
    allow_fallbacks: bool


class BatchSubmission(TypedDict):
    endpoint: str
    model: str
    provider: BatchProvider
    completion_window: str
    requests: list[BatchRequest]


class BatchUsage(TypedDict, total=False):
    prompt_tokens: int
    completion_tokens: int
    cost: float
    is_byok: bool
    cost_details: dict[str, float]


class BatchMessage(TypedDict):
    content: str


class BatchChoice(TypedDict):
    message: BatchMessage


class BatchResultBody(TypedDict):
    id: str
    choices: list[BatchChoice]
    usage: BatchUsage


class BatchResultResponse(TypedDict):
    status_code: int
    body: BatchResultBody


class BatchResultRow(TypedDict):
    custom_id: str
    error: dict[str, str] | None
    response: BatchResultResponse | None


def _batch_result(item: BatchRequest, prompt_tokens: int) -> BatchResultRow:
    usage: BatchUsage = {"prompt_tokens": prompt_tokens, "completion_tokens": 5}
    message: BatchMessage = {"content": item["body"]["session_id"]}
    body: BatchResultBody = {
        "id": item["custom_id"],
        "choices": [{"message": message}],
        "usage": usage,
    }
    response: BatchResultResponse = {"status_code": 200, "body": body}
    return {"custom_id": item["custom_id"], "error": None, "response": response}


@dataclass
class FakeRound:
    perf_path: Path
    archive_dir: Path
    fetch: Callable[[int, int], MetaculusQuestion | list[MetaculusQuestion]]
    fetch_calls: list[tuple[int, int]]


def _question(qid: int, post_id: int, qtype: str, title: str) -> MetaculusQuestion:
    shared: dict[str, object] = {
        "question_text": title,
        "id_of_question": qid,
        "id_of_post": post_id,
        "page_url": f"https://www.metaculus.com/questions/{post_id}/",
        "background_info": "Fetched background must be removed.",
        "resolution_criteria": f"Criteria for {qid}.",
        "fine_print": f"Fine print for {qid}.",
        "open_time": datetime(2026, 1, 1, tzinfo=UTC),
        "scheduled_resolution_time": datetime(2026, 12, 31, tzinfo=UTC),
        "resolution_string": f"API resolution {qid}",
    }
    if qtype == "binary":
        return BinaryQuestion.model_validate(shared)
    if qtype == "multiple_choice":
        return MultipleChoiceQuestion.model_validate({"options": ["A", "B", "C"], **shared})
    continuous: dict[str, object] = {
        "lower_bound": 0.0,
        "upper_bound": 100.0,
        "open_lower_bound": False,
        "open_upper_bound": qid == 103,
        "zero_point": None,
        "cdf_size": 201 if qid == 103 else 102,
        "nominal_lower_bound": 0.0,
        "nominal_upper_bound": 100.0,
        "unit_of_measure": "units",
    }
    question_data = {**continuous, **shared}
    if qtype == "discrete":
        return DiscreteQuestion.model_validate(question_data)
    if qtype == "numeric":
        return NumericQuestion.model_validate(question_data)
    raise ValueError(f"unknown question type {qtype!r}")


def write_fake_round(tmp_path: Path) -> FakeRound:
    specs = [
        (101, 201, "binary", "Same title", "2026-10-01T12:00:00+00:00", False),
        (102, 202, "multiple_choice", "Multiple choice", "2026-10-02T12:00:00+00:00", "A"),
        (103, 203, "numeric", "Numeric", "2026-10-03T12:00:00+00:00", 55.5),
        (104, 204, "discrete", "Discrete", "2026-10-04T12:00:00+00:00", "above_upper_bound"),
        (105, 205, "binary", "Same title", "2026-10-05T12:00:00+00:00", True),
        (106, 206, "binary", "On cutoff", "2026-09-17T23:00:00+00:00", False),
        (108, 208, "binary", "After release", "2026-10-18T00:01:00+00:00", True),
        (107, 207, "binary", "Missing archive", "2026-10-06T12:00:00+00:00", False),
    ]
    perf_rows: list[dict[str, Any]] = []
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    questions: dict[int, MetaculusQuestion] = {}
    for qid, post_id, qtype, title, timestamp, parsed in specs:
        if qid == 107:
            continue
        question = _question(qid, post_id, qtype, title)
        questions[qid] = question
        if qid != 107:
            our_forecast_values = [0.4, 0.3, 0.3] if qtype == "multiple_choice" else [0.01, 0.5, 0.99]
            perf_rows.append(
                {
                    "platform": "metaculus",
                    "post_id": post_id,
                    "question_id": qid,
                    "title": title,
                    "type": qtype,
                    "resolution_raw": str(parsed),
                    "resolution_parsed": parsed,
                    "our_prob_yes": 0.6 if qtype == "binary" else None,
                    "our_forecast_values": our_forecast_values,
                    "metaculus_scores": {"spot_peer_score": 1.25},
                    "options": ["A", "B", "C"] if qtype == "multiple_choice" else None,
                }
            )
        (archive_dir / f"{qid}.json").write_text(
            json.dumps(
                {
                    "platform": "metaculus",
                    "post_id": post_id,
                    "timestamp": timestamp,
                    "research_text": f"Archived research for question {qid}.",
                }
            ),
            encoding="utf-8",
        )
    perf_rows.append(
        {
            "platform": "metaculus",
            "post_id": 207,
            "question_id": 107,
            "title": "Missing archive",
            "type": "binary",
            "resolution_raw": "no",
            "resolution_parsed": False,
            "our_prob_yes": 0.6,
            "our_forecast_values": [0.4, 0.6],
            "metaculus_scores": {"spot_peer_score": 1.25},
            "options": None,
        }
    )
    (archive_dir / "106.json").write_text(
        json.dumps(
            {
                "platform": "metaculus",
                "post_id": 206,
                "timestamp": "2026-09-17T23:00:00+00:00",
                "research_text": "Cutoff research.",
            }
        ),
        encoding="utf-8",
    )
    perf_path = tmp_path / "perf.json"
    perf_path.write_text(json.dumps(perf_rows), encoding="utf-8")
    fetch_calls: list[tuple[int, int]] = []

    def fetch(post_id: int, question_id: int) -> MetaculusQuestion | list[MetaculusQuestion]:
        fetch_calls.append((post_id, question_id))
        if question_id == 102:
            sibling = _question(109, post_id, "binary", "Sibling")
            return [questions[102], sibling]
        return questions[question_id]

    return FakeRound(perf_path, archive_dir, fetch, fetch_calls)


def first_reply(qtype: str, tag: str) -> str:
    if qtype == "binary":
        body = {"question_type": "binary", "posterior_prob": 0.4}
    elif qtype == "multiple_choice":
        body = {"question_type": "multiple_choice", "option_probs": {"A": 0.4, "B": 0.3, "C": 0.3}}
    else:
        body = {
            "question_type": "numeric",
            "declared_percentiles": {str(p): 10 + 80 * p for p in STANDARD_PERCENTILES},
            "outcome_type": "continuous",
        }
    return f"{tag}\n```json\n{json.dumps(body)}\n```"


def update_reply(qtype: str, tag: str, kind: str = "none") -> str:
    return f"UPDATE: prior=0.4 revised=0.4 correction={kind}\n{first_reply(qtype, tag)}"


class FakeBacktestModel:
    def __init__(
        self,
        label: str,
        *,
        charged_usd: float | None = 0.001,
        price_from: BacktestModel | None = None,
        price_multiplier: float = 1.0,
        cached_share: float = 0.9,
        upstream_provider: str | None = None,
        repair_only_block: bool = False,
        api_error_first_draws: frozenset[int] = frozenset(),
        unparseable: frozenset[int] = frozenset(),
        empty_first_draws: frozenset[int] = frozenset(),
        events: list[Any] | None = None,
    ) -> None:
        self.label = label
        self.charged_usd = charged_usd
        self.price_from = price_from
        self.price_multiplier = price_multiplier
        self.cached_share = cached_share
        self.upstream_provider = upstream_provider or model_by_label(label).upstream_provider
        self.repair_only_block = repair_only_block
        self.api_error_first_draws = api_error_first_draws
        self.unparseable = unparseable
        self.empty_first_draws = empty_first_draws
        self.events = events if events is not None else []
        self.counter = 0
        self.first_counts: dict[str, int] = {}

    async def __call__(self, messages: list[dict[str, Any]], session: str) -> BenchReply:
        self.counter += 1
        call_number = self.counter
        blocks = messages[0]["content"]
        update = len(blocks) > 1 and UPDATE_ROUND_MARKER in blocks[1]["text"]
        if not update:
            self.first_counts[session] = self.first_counts.get(session, 0) + 1
        draw = self.first_counts.get(session, 0)
        index = len(self.events)
        start = time.monotonic_ns()
        self.events.append((self.label, session, messages, start, -1))
        await asyncio.sleep(0)
        end = time.monotonic_ns()
        self.events[index] = (self.label, session, messages, start, end)
        if not update and draw in self.api_error_first_draws:
            raise openai.OpenAIError("fake failure")
        prompt = blocks[0]["text"]
        qtype = (
            "multiple_choice"
            if "Multiple choice" in prompt
            else "numeric"
            if "Numeric" in prompt
            else "discrete"
            if "Discrete" in prompt
            else "binary"
        )
        tag = f"{self.label}-{call_number}"
        text = update_reply(qtype, tag) if update else first_reply(qtype, tag)
        if not update and draw in self.unparseable:
            text = tag
        if self.repair_only_block:
            text = text.replace("}\n```", ",}\n```")
        tokens = TokenCounts(
            prompt=1000, completion=300, cached=int(1000 * self.cached_share) if update else 0, reasoning=200
        )
        charge = self.charged_usd
        if not update and draw in self.empty_first_draws:
            text, tokens, charge = "", TokenCounts(prompt=0, completion=0, cached=0, reasoning=0), None
        if self.price_from:
            charge = (
                (
                    (tokens.prompt - tokens.cached) * self.price_from.input_usd_per_m
                    + tokens.cached * self.price_from.cache_read_usd_per_m
                    + tokens.completion * self.price_from.output_usd_per_m
                )
                / 1_000_000
                * self.price_multiplier
            )
        return BenchReply(
            ModelReply(text, tokens, charge),
            {},
            0,
            self.upstream_provider,
            tag,
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:01+00:00",
        )


class FakeBatchServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.batches: dict[str, BatchSubmission] = {}
        self.rate_limit = False
        self.fail_get = False
        self.fail_submit = False
        self.failed_batch = False
        self.item_cost = False
        self.bad_items = False
        self.polls: dict[str, int] = {}
        self.not_found_lookups = 0
        self.transient_lookups = 0
        self.byok = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.rate_limit:
            self.rate_limit = False
            return httpx.Response(429)
        if request.method == "POST":
            if self.fail_submit:
                raise httpx.ReadError("submission outcome unknown")
            payload = json.loads(request.content)
            assert list(payload) == ["endpoint", "model", "provider", "completion_window", "requests"]
            batch_id = str(len(self.batches))
            self.batches[batch_id] = payload
            return httpx.Response(202, json={"id": batch_id, "status": "validating"})
        batch_id = request.url.path.split("/")[-2 if request.url.path.endswith("/results") else -1]
        if self.transient_lookups:
            self.transient_lookups -= 1
            raise httpx.ConnectTimeout("simulated network blip")
        if self.fail_get:
            raise httpx.ReadError("simulated interruption")
        payload = self.batches[batch_id]
        if request.url.path.endswith("/results"):
            rows = [
                _batch_result(item, (payload["requests"].index(item) + 1) * 10)
                for item in reversed(payload["requests"])
            ]
            if self.item_cost:
                for row in rows:
                    response = row["response"]
                    assert response is not None
                    response["body"]["usage"].update(self.usage_charging(0.02 / len(rows)))
            if self.bad_items:
                rows[0]["error"], rows[0]["response"] = {"message": "item failed"}, None
                response = rows[1]["response"]
                assert response is not None
                response["body"]["choices"][0]["message"]["content"] = ""
            offset = int(request.url.params.get("cursor", "0"))
            return httpx.Response(
                200,
                json={
                    "data": rows[offset : offset + 1],
                    "has_more": offset + 1 < len(rows),
                    "next_cursor": str(offset + 1),
                },
            )
        if self.not_found_lookups:
            self.not_found_lookups -= 1
            return httpx.Response(404, json={"error": {"code": 404, "message": f"Batch job {batch_id} not found."}})
        if self.failed_batch:
            return httpx.Response(
                200, json={"id": batch_id, "status": "failed", "error": {"message": "failed upstream"}}
            )
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        if self.polls[batch_id] <= 2:
            return httpx.Response(
                200, json={"id": batch_id, "status": ("validating", "in_progress")[self.polls[batch_id] - 1]}
            )
        return httpx.Response(
            200,
            json={
                "id": batch_id,
                "status": "completed",
                "created_at": 1,
                "finalized_at": 2,
                "usage": self.usage_charging(0.02),
            },
        )

    def usage_charging(self, charge: float) -> BatchUsage:
        if self.byok:
            byok_usage: BatchUsage = {
                "cost": 0.0,
                "is_byok": True,
                "cost_details": {"upstream_inference_cost": charge},
            }
            return byok_usage
        usage: BatchUsage = {"cost": charge}
        return usage
