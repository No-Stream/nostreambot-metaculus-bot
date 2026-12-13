"""Offline contract tests for the paid agent forecaster probe."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from forecasting_tools import BinaryQuestion, GeneralLlm, MetaculusQuestion
from forecasting_tools.ai_models import general_llm
from litellm.types.utils import Choices, Message, ModelResponse, Usage

from metaculus_bot import forecaster
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import CONTINUATION_MAX_PYTHON_CALLS
from metaculus_bot.llm_configs import ASTRA_FORECASTER, OPUS_FORECASTER, SOL_FORECASTER
from metaculus_bot.research import agentic_gap_fill
from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST
from metaculus_bot.research.agentic.types import (
    CallUsage,
    ContinuationContext,
    LoopConfig,
    LoopResult,
    LoopTelemetry,
    ResearchLoopResult,
)
from metaculus_bot.research.image_persistence import ImageAssetIngestError, persist_image_views
from metaculus_bot.research.persistence import ResearchPersistenceWriter
from metaculus_bot.time_budget import QuestionTimeBudget
from scripts.probes import agent_forecaster_probe as probe
from scripts.probes.agent_forecaster_probe import (
    PRODUCTION_RESEARCH_FLAGS,
    _CallCapture,
    apply_production_research_flags,
    build_forecaster,
    load_question_by_post_id,
    load_question_by_qid,
    parse_args,
    run_question,
    run_questions,
)
from scripts.probes.peer_replay import make_snapshot
from tests.agentic_fakes import prior_call, response, tool_call
from tests.pipeline_test_helpers import CANNED_BINARY_REASONING, make_e2e_bot, make_real_binary_question
from tests.test_agentic_gap_fill import _fake_tools
from tests.test_image_persistence import _image_view


@dataclass
class _FakeForecastReport:
    explanation: str
    prediction: float

    def to_json(self) -> dict[str, Any]:
        return {"prediction": self.prediction}


class TestAgentForecasterProbe:
    @pytest.mark.parametrize("multipart", [False, True])
    async def test_continuation_counts_each_tool_turn(self, multipart: bool) -> None:
        async def completion(**kwargs: Any) -> ModelResponse:
            return ModelResponse(usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12))

        capture = _CallCapture(
            bot=MagicMock(),
            original_loop=MagicMock(),
            original_completion=completion,
            original_member_completion=MagicMock(),
            original_research=MagicMock(),
        )
        instruction = forecaster.CONTINUATION_INSTRUCTION.format(max_calls=CONTINUATION_MAX_PYTHON_CALLS)
        content = [{"type": "text", "text": instruction + "forecast"}] if multipart else instruction + "forecast"
        messages = [{"role": "user", "content": content}]
        await capture.capture_completion(messages=messages)
        messages.extend([{"role": "assistant", "content": None}, {"role": "tool", "content": "result"}])
        await capture.capture_completion(messages=messages)
        assert len(capture.continuation_calls) == 2
        assert capture.turn_output_tokens == []

    def test_production_research_flags_default_on_and_explicit_values_win(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # apply_production_research_flags writes with setdefault, which delenv on an unset name cannot undo.
        monkeypatch.setattr(os, "environ", os.environ.copy())
        for name in PRODUCTION_RESEARCH_FLAGS:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("NATIVE_SEARCH_ENABLED", "false")
        apply_production_research_flags()
        assert os.environ["GAP_FILL_V2_ENABLED"] == "true"
        assert os.environ["NATIVE_SEARCH_ENABLED"] == "false"

    def test_spend_gate_requires_explicit_acceptance(self) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--qid", "12"])

    def test_args_accept_question_and_post_ids_and_loop_only_mode(self) -> None:
        args = parse_args(["--qid", "12", "--post-id", "34", "--loop-only", "--i-accept-spend"])

        assert args.qids == [12]
        assert args.post_ids == [34]
        assert args.loop_only is True
        assert args.max_usd is None

    def test_forecaster_is_nonpublishing_and_uses_the_selected_roster(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[dict[str, Any]] = []

        class FakeForecaster:
            def __init__(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.TemplateForecaster", FakeForecaster)

        build_forecaster(loop_only=True, research_sink=lambda **kwargs: None)
        assert callable(calls[-1]["research_sink"])
        assert calls[-1]["publish_reports_to_metaculus"] is False
        assert calls[-1]["is_benchmarking"] is False
        assert calls[-1]["llms"]["forecasters"] == [OPUS_FORECASTER]

        build_forecaster(loop_only=False)
        assert calls[-1]["llms"]["forecasters"] == [OPUS_FORECASTER, ASTRA_FORECASTER, SOL_FORECASTER]

    def test_question_ids_resolve_through_archived_url_or_post_endpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        question = BinaryQuestion(
            question_text="Will it happen?",
            page_url="https://www.metaculus.com/questions/34/",
            id_of_question=12,
            id_of_post=34,
        )
        (tmp_path / "12.jsonl").write_text(
            json.dumps({"qid": 12, "page_url": question.page_url, "timestamp": "2026-12-01"})
        )
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.record_source", lambda _: "artifact")
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.METACULUS_CLIENT.get_question_by_url", lambda url: question
        )
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.METACULUS_CLIENT.get_question_by_post_id", lambda post_id: question
        )

        assert load_question_by_qid(12, tmp_path) == question
        assert load_question_by_post_id(34) == question

    @pytest.mark.parametrize("threshold", [0.5, 0.6])
    async def test_question_cap_stops_before_second_question(self, tmp_path: Path, threshold: float) -> None:
        questions = [
            BinaryQuestion(
                question_text=f"Question {index}", page_url=f"https://example.com/{index}", id_of_question=index
            )
            for index in (1, 2)
        ]
        started: list[int] = []

        class FakeBot:
            pass

        async def fake_question_runner(bot: Any, question: MetaculusQuestion) -> dict[str, Any]:
            assert question.id_of_question is not None
            started.append(question.id_of_question)
            return {
                "question_id": question.id_of_question,
                "total_spend_usd": 0.6,
                "comment": "# Comment",
                "peer_transcript": "## Research agent transcript",
            }

        result = await run_questions(
            FakeBot(),
            questions,
            output_dir=tmp_path,
            max_usd=threshold,
            question_runner=fake_question_runner,
        )

        assert started == [1]
        assert len(result["questions"]) == 1
        assert (tmp_path / "1.comment.txt").read_text() == "# Comment"
        assert json.loads((tmp_path / "probe.json").read_text())["total_spend_usd"] == 0.6

    async def test_first_result_survives_failure_of_next_question(self, tmp_path: Path) -> None:
        questions = [
            BinaryQuestion(question_text="Question", page_url="https://example.com", id_of_question=index)
            for index in (1, 2)
        ]

        async def runner(bot: Any, question: MetaculusQuestion) -> dict[str, Any]:
            if question.id_of_question == 2:
                raise RuntimeError("failed")
            return {
                "question_id": 1,
                "total_spend_usd": 0.4,
                "comment": "comment",
                "peer_transcript": "peer",
                "private_capture": {"research_transcript": [{"role": "assistant", "content": "private"}]},
            }

        with pytest.raises(RuntimeError):
            await run_questions(None, questions, output_dir=tmp_path, max_usd=None, question_runner=runner)
        assert json.loads((tmp_path / "probe.json").read_text())["total_spend_usd"] == 0.4
        assert json.loads((tmp_path / "1.private.json").read_text())["research_transcript"][0]["content"] == "private"

    def test_replay_requires_separate_consent_and_no_live_ids(self, tmp_path: Path) -> None:
        path = tmp_path / "one.peers.json"
        args = ["--replay-peers", str(path)]
        with pytest.raises(SystemExit):
            parse_args(args)
        args.append("--i-accept-spend")
        assert parse_args(args).replay_peers == path
        for conflicting in (["--qid", "1"], ["--post-id", "1"], ["--loop-only"]):
            with pytest.raises(SystemExit):
                parse_args(args + conflicting)

    def test_archived_images_resolve_relative_to_probe(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        image = _image_view("https://example.com/plot")
        images = persist_image_views([image], {}, output_dir="research_outputs")
        output = tmp_path / "probe"
        probe.archive_research(
            output,
            qid=42,
            page_url=image.source_url,
            question_text="x",
            research_text="y",
            providers_used=[],
            gap_fill_used=True,
            gap_fill_v2={"images": images},
        )
        archive = next(output.rglob("*.jsonl"))
        saved = json.loads(archive.read_text())["gap_fill_v2"]["images"][0]
        assert (archive.parent / saved["asset_path"]).read_bytes() == image.png_bytes

    def test_missing_image_preserves_archive(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        image = _image_view("https://example.com/plot")
        images = persist_image_views([image], {}, output_dir="elsewhere")
        with pytest.raises(ImageAssetIngestError):
            probe.archive_research(
                tmp_path,
                qid=42,
                page_url=image.source_url,
                question_text="x",
                research_text="y",
                providers_used=[],
                gap_fill_used=True,
                gap_fill_v2={"images": images},
            )
        assert json.loads(next(tmp_path.rglob("*.jsonl")).read_text())["research_text"] == "y"

    async def test_failed_forecast_persists_completed_research_and_spend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bot = build_forecaster(loop_only=True)
        question = make_real_binary_question()
        transcript = [{"role": "assistant", "content": "dated evidence"}]

        async def complete_loop(*args: Any, **kwargs: Any) -> LoopResult:
            return LoopResult(findings_markdown="", telemetry=LoopTelemetry(steps=1), transcript=transcript)

        async def fail(questions: Sequence[MetaculusQuestion]) -> None:
            await agentic_gap_fill.run_agentic_loop("system", "brief", [], LoopConfig(model="test"))
            bot._prepare_peer_inputs(questions[0], "original briefing", None)
            assert json.loads(next(tmp_path.glob("*.peers.json")).read_text())["member_research"] == "original briefing"
            raise RuntimeError("fixture failure")

        monkeypatch.setattr(agentic_gap_fill, "run_agentic_loop", complete_loop)
        monkeypatch.setattr(bot, "forecast_questions", fail)
        monkeypatch.setattr(
            probe,
            "role_spend_rows",
            lambda: [SimpleNamespace(role="agent", key_alias="test", usd=0.4, charged_usd=0.4, calls=1)],
        )
        with pytest.raises(RuntimeError):
            await run_questions(bot, [question], output_dir=tmp_path, max_usd=None)
        saved = json.loads((tmp_path / "probe.json").read_text())
        assert saved["total_spend_usd"] == 0.4
        (entry,) = saved["questions"]
        assert entry["error_type"] == "RuntimeError"
        assert json.loads((tmp_path / entry["peer_input_file"]).read_text())["member_research"] == "original briefing"
        assert entry["mean_prediction"] is None
        private = json.loads((tmp_path / entry["private_file"]).read_text())
        assert private["research_transcript"] == transcript
        assert private["error"] == "fixture failure"
        assert entry["peer_transcript"] == (tmp_path / entry["peer_transcript_file"]).read_text()
        assert entry["peer_transcript"]

    async def test_question_metrics_capture_loop_continuation_and_role_spend(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        question = BinaryQuestion(
            question_text="Will it happen?",
            page_url="https://example.com/1",
            id_of_question=1,
            id_of_post=1,
        )
        telemetry = LoopTelemetry(
            steps=2,
            per_call_usage=[CallUsage(1, 100, 10, 20, 30, 2)],
            tool_calls=3,
            per_tool_counts={"run_python": 1},
            cache_read_tokens=20,
            cache_write_tokens=30,
            wall_s=4.5,
        )

        async def unused_call(*args: Any, **kwargs: Any) -> Any:
            return None

        loop_result = LoopResult(
            findings_markdown="findings",
            telemetry=telemetry,
            transcript=[
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "private", "function": {"name": PRIVATE_FORECAST, "arguments": '{"probability": 0.2}'}}
                    ],
                },
                {"role": "tool", "name": PRIVATE_FORECAST, "tool_call_id": "private", "content": "saved"},
                {
                    "role": "assistant",
                    "content": "Research evidence revised estimate to 0.6",
                    "tool_calls": [
                        {"id": "ok", "function": {"name": "search", "arguments": "{}"}},
                        {"id": "failed", "function": {"name": "calculate", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "name": "search", "tool_call_id": "ok", "content": "evidence"},
                {"role": "tool", "name": "calculate", "tool_call_id": "failed", "content": "error"},
            ],
            continuation_context=ContinuationContext(
                messages=[], tools_json=[], llm_call=unused_call, driver_model="opus"
            ),
        )

        async def fake_loop(*args: Any, **kwargs: Any) -> LoopResult:
            return loop_result

        async def fake_completion(**kwargs: Any) -> ModelResponse:
            assert "messages" in kwargs  # litellm.acompletion is called with keyword arguments only
            return ModelResponse(
                choices=[Choices(message=Message(role="assistant", content="forecast"), finish_reason="stop", index=0)],
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=25,
                    total_tokens=125,
                    prompt_tokens_details={"cached_tokens": 10},
                ),
            )

        class FakeBot:
            def __init__(self) -> None:
                self._forecaster_llms = [OPUS_FORECASTER]

            async def run_research_with_loop(
                self, question: MetaculusQuestion, time_budget: QuestionTimeBudget | None = None
            ) -> tuple[str, ResearchLoopResult | None]:
                return "research", None

            async def forecast_questions(self, questions: Sequence[MetaculusQuestion]) -> list[_FakeForecastReport]:
                await agentic_gap_fill.run_agentic_loop("system", "brief", [], LoopConfig(model="test"))
                await agentic_llm.acompletion(
                    model="openrouter/anthropic/claude-opus-5.5",
                    messages=[
                        {
                            "role": "user",
                            "content": forecaster.CONTINUATION_INSTRUCTION.format(
                                max_calls=CONTINUATION_MAX_PYTHON_CALLS
                            ),
                        }
                    ],
                )
                from_peer = [{"role": "user", "content": "Public research evidence"}]
                await general_llm.acompletion(model=OPUS_FORECASTER.model, messages=from_peer)
                return [_FakeForecastReport(explanation="# Comment", prediction=0.6)]

        async def no_callback_drain(factory: Any) -> Any:
            return await factory()

        monkeypatch.setattr("metaculus_bot.research.agentic_gap_fill.run_agentic_loop", fake_loop)
        monkeypatch.setattr("metaculus_bot.research.agentic.llm.acompletion", fake_completion)
        monkeypatch.setattr("forecasting_tools.ai_models.general_llm.acompletion", fake_completion)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe._forecast_with_callback_drain", no_callback_drain)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.reset_role_spend", lambda: None)
        monkeypatch.setattr("scripts.probes.agent_forecaster_probe.log_role_spend", lambda: None)
        monkeypatch.setattr(
            "scripts.probes.agent_forecaster_probe.role_spend_rows",
            lambda: [SimpleNamespace(role="agent", key_alias="donated", usd=0.4, charged_usd=0.4, calls=1)],
        )

        result = await run_question(FakeBot(), question)
        assert result["private_capture"]["research_transcript"] == loop_result.transcript

        assert result["loop_telemetry"]["per_call_usage"][0]["prompt_tokens"] == 100
        assert result["loop_telemetry"]["steps"] == 2
        assert result["loop_telemetry"]["python_calls"] == 1
        assert result["loop_telemetry"]["output_tokens_per_step"] == []
        assert result["continuation_forecast"]["cache_read_tokens"] == 10
        assert result["peer_transcript_chars"] > 0
        assert result["dollars_by_role"][0]["role"] == "agent"
        assert result["mean_prediction"] == 0.6
        assert result["comment"] == "# Comment"

        async def fixed_result(bot: Any, question: MetaculusQuestion) -> dict[str, Any]:
            return result

        await run_questions(
            FakeBot(),
            [question],
            output_dir=tmp_path,
            max_usd=None,
            question_runner=fixed_result,
        )
        saved = json.loads((tmp_path / "probe.json").read_text())["questions"][0]
        private = json.loads((tmp_path / "1.private.json").read_text())
        assert private["member_inputs"][OPUS_FORECASTER.model] == [
            [{"role": "user", "content": "Public research evidence"}]
        ]
        assert "0.2" in json.dumps(private["research_transcript"])
        assert "error" in json.dumps(private["research_transcript"])
        assert "0.2" not in (tmp_path / "1.peer_transcript.txt").read_text()
        assert "0.2" not in (tmp_path / "1.comment.txt").read_text()
        assert saved["loop_telemetry"]["per_call_usage"][0]["tool_calls"] == 2
        assert saved["loop_telemetry"]["steps"] == 2
        assert saved["continuation_forecast"]["cache_read_tokens"] == 10
        assert saved["peer_transcript_file"] == "1.peer_transcript.txt"
        assert saved["comment_file"] == "1.comment.txt"
        assert "private_capture" not in saved
        assert json.loads((tmp_path / "1.private.json").read_text())["research_transcript"] == loop_result.transcript
        assert (tmp_path / "1.peer_transcript.txt").read_text() == result["peer_transcript"]


class TestProbePipeline:
    def test_replay_cli_runs_only_peers_from_a_saved_snapshot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        question = make_real_binary_question()
        path = tmp_path / "original.peers.json"
        evidence = "fixture-evidence-14821"
        path.write_text(json.dumps(make_snapshot(question, evidence, None, ())))
        monkeypatch.setattr(sys, "argv", ["probe", "--replay-peers", str(path), "--i-accept-spend"])
        monkeypatch.setattr(probe, "DEFAULT_OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(probe, "install_role_spend_tracker", lambda: None)
        requests = []

        async def completion(**kwargs: Any) -> ModelResponse:
            requests.append(kwargs["model"])
            assert evidence in json.dumps(kwargs["messages"])
            return ModelResponse(
                choices=[
                    Choices(
                        message=Message(role="assistant", content=CANNED_BINARY_REASONING),
                        finish_reason="stop",
                        index=0,
                    )
                ],
                usage=Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12),
            )

        monkeypatch.setattr(general_llm, "acompletion", completion)
        probe.main()
        assert sorted(requests) == sorted([ASTRA_FORECASTER.model, SOL_FORECASTER.model])
        (summary,) = tmp_path.glob("*/probe.json")
        (saved,) = json.loads(summary.read_text())["questions"]
        assert saved["question_id"] == question.id_of_question
        assert set(saved["peer_predictions"]) == set(requests)
        for prediction in saved["peer_predictions"].values():
            assert prediction["prediction_value"] == pytest.approx(0.22)
        private = json.loads((summary.parent / saved["private_file"]).read_text())
        assert private["continuation"] == []
        assert private["research_transcript"] == []
        assert set(private["member_outputs"]) == set(requests)

    @pytest.mark.parametrize(("loop_only", "exhausted"), [(False, False), (True, False), (True, True)])
    async def test_real_loop_and_forecasts_persist_private_and_peer_evidence(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loop_only: bool, exhausted: bool
    ) -> None:
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        question = make_real_binary_question()
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        if exhausted:
            monkeypatch.setattr(forecaster, "CONTINUATION_MAX_STEPS", 1)
        if not loop_only:
            bot._forecaster_llms.append(GeneralLlm(model="peer-one"))
        archive = ResearchPersistenceWriter("probe", "metaculus", "", "test")
        bot._research._research_sink = archive.record
        scripted = [
            response(tool_calls=[prior_call(), tool_call("fetch", "fetch", {"url": "https://example.com/data"})]),
            response("The evidence changes my assessment.", [tool_call("bad", "unknown_tool", {})]),
            response("Final research findings."),
            response(tool_calls=[tool_call("calculation", "run_python", {"code": "print(123 * 37)"})]),
            response(CANNED_BINARY_REASONING),
        ]
        loop_requests: list[Any] = []
        peer_requests: list[Any] = []

        async def loop_completion(**kwargs: Any) -> ModelResponse:
            loop_requests.append(kwargs["messages"])
            item = scripted.pop(0)
            return ModelResponse(
                choices=[{"index": 0, "finish_reason": "stop", "message": item.choices[0].message.model_dump()}],
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    prompt_tokens_details={"cached_tokens": 20},
                ),
            )

        async def peer_completion(**kwargs: Any) -> ModelResponse:
            peer_requests.append(kwargs["messages"])
            return ModelResponse(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": CANNED_BINARY_REASONING},
                    }
                ],
                usage=Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
            )

        monkeypatch.setattr(agentic_llm, "acompletion", loop_completion)
        monkeypatch.setattr(general_llm, "acompletion", peer_completion)
        monkeypatch.setattr(
            "metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools", lambda *args, **kwargs: _fake_tools()
        )
        monkeypatch.setattr(bot._research, "_select_research_providers", lambda **kwargs: [])

        async def providers(*args: Any, **kwargs: Any) -> tuple[str, list[Any], None]:
            return "Research briefing.", [], None

        monkeypatch.setattr(bot._research, "_run_providers_parallel", providers)
        await run_questions(bot, [question], output_dir=tmp_path, max_usd=None)
        archive_path = archive.flush(str(tmp_path))
        assert archive_path is not None
        archive_record = json.loads(archive_path.read_text())
        assert archive_record["gap_fill_v2"]["transcript"]
        saved = json.loads((tmp_path / "probe.json").read_text())["questions"][0]
        private = json.loads((tmp_path / f"{question.id_of_question}.private.json").read_text())
        transcript = private["research_transcript"]
        assert transcript == archive_record["gap_fill_v2"]["transcript"]
        calls = {call["id"]: call["function"] for turn in transcript for call in turn.get("tool_calls") or []}
        assert json.loads(calls["pre"]["arguments"])["posterior_prob"] == 0.375
        results = {turn["tool_call_id"]: turn for turn in transcript if turn["role"] == "tool"}
        assert results["fetch"]["name"] == "fetch"
        assert results["bad"]["name"] == "unknown_tool"
        assert all(turn in loop_requests[-1] for turn in results.values())
        if exhausted:
            assert private["member_inputs"][OPUS_FORECASTER.model] == peer_requests
            assert private["member_outputs"][OPUS_FORECASTER.model][0]["content"] == CANNED_BINARY_REASONING
        elif loop_only:
            assert peer_requests == []
            assert private["member_inputs"] == private["member_outputs"] == {}
        else:
            assert private["member_inputs"]["peer-one"] == peer_requests
            assert private["member_outputs"]["peer-one"][0]["content"] == CANNED_BINARY_REASONING
        assert "0.375" not in json.dumps(peer_requests)
        assert "0.375" not in (tmp_path / saved["peer_transcript_file"]).read_text()
        assert "0.375" not in (tmp_path / saved["comment_file"]).read_text()
        assert saved["continuation_forecast"]["cache_read_tokens"] == (20 if exhausted else 40)
        assert len(loop_requests) == (4 if exhausted else 5)
        exchange = private["continuation"]
        if not exhausted:
            assert exchange.pop()["content"] == CANNED_BINARY_REASONING
        assert exchange[-1]["tool_call_id"] == "calculation"
        assert exchange[-1]["role"] == "tool"
        assert exchange[-2]["tool_calls"][0]["id"] == "calculation"
        snapshot = json.loads((tmp_path / saved["peer_input_file"]).read_text())
        assert saved["peer_transcript"] in snapshot["member_research"]
        assert "0.375" not in json.dumps(snapshot)


class TestCallCapture:
    async def test_failed_transport_attempts_keep_timing_and_private_diagnostics(self) -> None:
        async def timeout(**kwargs: Any) -> None:
            raise TimeoutError("fixture timeout")

        capture = _CallCapture(build_forecaster(loop_only=True), MagicMock(), timeout, timeout, MagicMock())
        instruction = forecaster.CONTINUATION_INSTRUCTION.format(max_calls=CONTINUATION_MAX_PYTHON_CALLS)
        with pytest.raises(TimeoutError):
            await capture.capture_completion(
                model=OPUS_FORECASTER.model, messages=[{"role": "user", "content": instruction}]
            )
        with pytest.raises(TimeoutError):
            await capture.capture_member_completion(model=OPUS_FORECASTER.model, messages=[])
        for call in [capture.continuation_calls[0], capture.member_calls[OPUS_FORECASTER.model][0]]:
            assert call["wall_seconds"] >= 0
            assert call["error_type"] == "TimeoutError"
        assert [error["message"] for error in capture.failures] == ["fixture timeout", "fixture timeout"]

    @pytest.mark.asyncio
    async def test_completion_wrapper_accepts_litellm_keyword_call(self) -> None:
        async def litellm_shaped(**kwargs: Any) -> ModelResponse:
            return ModelResponse(
                choices=[Choices(message=Message(role="assistant", content="ok"), finish_reason="stop", index=0)],
                usage=Usage(prompt_tokens=10, completion_tokens=7, total_tokens=17),
            )

        async def unused(*args: Any, **kwargs: Any) -> Any:
            return None

        capture = _CallCapture(build_forecaster(loop_only=True), unused, litellm_shaped, unused, unused)
        await capture.capture_completion(
            model="openrouter/anthropic/claude-opus-5.5", messages=[{"role": "user", "content": "q"}], tools=[]
        )
        assert capture.turn_output_tokens == [7]
