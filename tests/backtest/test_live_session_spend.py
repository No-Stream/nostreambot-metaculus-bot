import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from metaculus_bot.backtest.live.briefing import BriefingSnapshot
from metaculus_bot.backtest.live.session import _row
from metaculus_bot.backtest.live.trace import QuestionSpend, QuestionSpendCap, _KeyTracker, question_spend
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED
from metaculus_bot.exceptions import UnitMismatchError
from tests.pipeline_test_helpers import make_real_binary_question


async def test_exhausted_cap_keeps_locally_parsed_forecast(tmp_path: Path) -> None:
    question = make_real_binary_question()
    assert question.id_of_question is not None
    snapshot = BriefingSnapshot(question.id_of_question, "", tmp_path, {}, [], [], [], 0, {}, "", "")
    parser = Mock()
    payload = {"question_type": "binary", "posterior_prob": 0.4}
    text = f"STRUCTURED FORECAST\n```json\n{json.dumps(payload)}\n```"
    token = question_spend.set(QuestionSpend(limit=1, previous=1, initial={}))
    try:
        row = await _row(question, snapshot, "simple_pre", "haiku", text=text, error=None, parser=parser)
        with pytest.raises(QuestionSpendCap):
            await _KeyTracker().async_pre_call_deployment_hook({}, "acompletion")
    finally:
        question_spend.reset(token)
    assert row.status == STATUS_FORECAST_EXTRACTED
    assert row.forecast == pytest.approx(0.4)
    parser.assert_not_called()


async def test_exhausted_cap_marks_a_parser_attempt_as_session_failed(tmp_path: Path, monkeypatch) -> None:
    question = make_real_binary_question()
    assert question.id_of_question is not None
    snapshot = BriefingSnapshot(question.id_of_question, "", tmp_path, {}, [], [], [], 0, {}, "", "")
    parser = Mock(model="test/parser")
    attempts = []

    async def blocked_call(*args, **kwargs):
        attempts.append(True)
        await _KeyTracker().async_pre_call_deployment_hook({}, "acompletion")

    monkeypatch.setattr(
        "metaculus_bot.structured_parse._build_constrained_llm", lambda *args: Mock(invoke=blocked_call)
    )
    monkeypatch.setattr("metaculus_bot.structured_parse.structure_output", blocked_call)
    token = question_spend.set(QuestionSpend(limit=1, previous=1, initial={}))
    try:
        row = await _row(
            question, snapshot, "simple_pre", "haiku", text="No probability given.", error=None, parser=parser
        )
    finally:
        question_spend.reset(token)
    assert attempts
    assert row.status == "session_failed"
    assert row.error == "question_spend_cap"


async def test_exhausted_cap_does_not_hide_a_unit_mismatch(tmp_path: Path, monkeypatch) -> None:
    question = make_real_binary_question()
    assert question.id_of_question is not None
    snapshot = BriefingSnapshot(question.id_of_question, "", tmp_path, {}, [], [], [], 0, {}, "", "")

    async def invalid_units(*args, **kwargs):
        raise UnitMismatchError("wrong units")

    monkeypatch.setattr("metaculus_bot.backtest.live.session.extract_reply", invalid_units)
    token = question_spend.set(QuestionSpend(limit=1, previous=1, initial={}))
    try:
        row = await _row(question, snapshot, "simple_pre", "haiku", text="data", error=None, parser=Mock())
    finally:
        question_spend.reset(token)
    assert row.status == "unit_mismatch"
