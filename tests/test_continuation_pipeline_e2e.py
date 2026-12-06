import json
import logging
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from forecasting_tools import GeneralLlm, NumericQuestion
from forecasting_tools.data_models.questions import DateQuestion
from litellm import ModelResponse

from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.constants import GAP_FILL_V2_FALLBACK_CONFIG
from metaculus_bot.fallback_openrouter import FallbackOpenRouterLlm, MultimodalLlm
from metaculus_bot.forecaster_runners import _forecaster_input
from metaculus_bot.llm_configs import OPUS_FORECASTER
from metaculus_bot.numeric.config import STANDARD_PERCENTILES, elicit_per_bin
from metaculus_bot.numeric.date_axis import as_epoch_question
from metaculus_bot.numeric.pmf_grid import pmf_grid
from metaculus_bot.research.agentic import python_tool
from metaculus_bot.research.agentic.types import ContinuationContext, ResearchLoopResult
from tests.agentic_fakes import FakeLlm, plan_call, response, tool_call
from tests.pipeline_test_helpers import (
    CANNED_BINARY_REASONING,
    CANNED_MC_REASONING,
    CANNED_NUMERIC_REASONING,
    make_count_question,
    make_e2e_bot,
    make_real_binary_question,
    make_real_date_question,
    make_real_mc_question,
    make_real_numeric_question,
    metaculus_url,
    on_mantic,
)
from tests.test_agentic_gap_fill import _fake_tools, _happy_path_llm, _patch_loop_internals
from tests.test_agentic_images import _image


def _reply(question):
    if isinstance(question, DateQuestion) and not elicit_per_bin(as_epoch_question(question)):
        span = question.upper_bound - question.lower_bound
        values = {
            str(p): (question.lower_bound + span * (i / (len(STANDARD_PERCENTILES) - 1))).isoformat()
            for i, p in enumerate(STANDARD_PERCENTILES)
        }
        payload = {"question_type": "date", "declared_percentiles": values}
        return "```json\n" + json.dumps(payload) + "\n```"
    view = as_epoch_question(question) if isinstance(question, DateQuestion) else question
    if isinstance(view, NumericQuestion) and elicit_per_bin(view):
        keys = pmf_grid(view).keys
        payload = {"question_type": "pmf", "bin_probs": {key: 1 / len(keys) for key in keys}}
        return "```json\n" + json.dumps(payload) + "\n```"
    if question.question_type == "binary":
        return CANNED_BINARY_REASONING
    if question.question_type == "multiple_choice":
        return CANNED_MC_REASONING
    return CANNED_NUMERIC_REASONING


class TestForecastPipeline:
    def test_anchor_chart_and_peer_images_are_sent_together(self):
        image = _image("https://charts.example/a.png")
        prompt = _forecaster_input("prompt", "Y2hhcnQ=", (image,))
        messages = MultimodalLlm(model="openrouter/openai/gpt-4o").model_input_to_message(prompt)
        parts = messages[0]["content"]
        assert [part["type"] for part in parts] == ["text", "image_url", "image_url"]
        assert parts[-1]["image_url"]["url"].endswith("Y2hhcnQ=")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("continuation_fails", [False, True])
    async def test_peers_receive_images_through_donated_key_fallback_without_duplicating_continuation(
        self, monkeypatch, continuation_fails
    ):
        images = [_image(f"https://charts.example/{i}.png", image_id=f"i{i}") for i in range(2)]
        transport = FakeLlm([response(content=CANNED_BINARY_REASONING)])

        async def continuation(messages, tools):
            reply = await transport(messages, tools)
            if continuation_fails:
                raise TypeError("continuation failed")
            return reply

        context = ContinuationContext(
            [{"role": "user", "content": "existing research"}], [], continuation, OPUS_FORECASTER.model
        )
        result = ResearchLoopResult(OPUS_FORECASTER.model, "concluded", "findings", "transcript", context, images)
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [
            MultimodalLlm(model=OPUS_FORECASTER.model, allowed_tries=1),
            FallbackOpenRouterLlm(
                model="openrouter/openai/gpt-4o",
                primary_api_key="donated",
                secondary_api_key="personal",
                allowed_tries=1,
            ),
            MultimodalLlm(model="openrouter/openai/gpt-4o", allowed_tries=1),
        ]
        calls = []

        async def direct(*, messages, **kwargs):
            calls.append((kwargs.get("api_key"), messages))
            if kwargs.get("api_key") == "donated":
                raise ValueError("401 unauthorized")
            return ModelResponse(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": CANNED_BINARY_REASONING},
                    }
                ],
                usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )

        async def research(_question, time_budget=None):
            return "bundle", result

        monkeypatch.setattr("forecasting_tools.ai_models.general_llm.acompletion", direct)
        monkeypatch.setattr("metaculus_bot.fallback_openrouter.record_donated_key_fallback", AsyncMock())
        with patch.object(bot, "run_research_with_loop", research), patch.object(bot, "_get_notepad") as notepad:
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 3
        assert len(calls) == (4 if continuation_fails else 3)
        for _, messages in calls:
            assert len(messages) == 1
            content = messages[0]["content"]
            assert [part["type"] for part in content] == ["text", "image_url", "image_url"]
            assert all(
                image.image_id in content[0]["text"] and image.source_url in content[0]["text"] for image in images
            )
        assert all(not isinstance(message.get("content"), list) for message in transport.calls[-1]["messages"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_file", [True, False])
    async def test_python_continuation_reads_research_workspace_and_cleans_up(self, with_file, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        transport = _happy_path_llm()
        arguments: dict[str, Any] = {"code": "print(sum(map(int, open('data.csv'))))" if with_file else "print(2 + 3)"}
        if with_file:
            arguments["input_files"] = ["data.csv"]
        transport._responses[-1] = response(tool_calls=[tool_call("python", "run_python", arguments)])
        transport._responses.append(response(content=CANNED_BINARY_REASONING))
        tools = _fake_tools()
        fetch = next(tool for tool in tools if tool.name == "fetch")
        original_fetch = fetch.handler
        paths = []

        async def fetch_with_file(**kwargs):
            workspace = python_tool.workspace.get()
            paths.append(workspace.path)
            (workspace.path / "data.csv").write_text("2\n3\n")
            workspace.sources["data.csv"] = kwargs["url"]
            return await original_fetch(**kwargs)

        fetch.handler = fetch_with_file
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        with (
            patch("metaculus_bot.research.agentic.loop.build_default_llm_call", return_value=transport),
            patch("metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools", return_value=tools),
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[]),
            patch.object(bot._research, "_run_providers_parallel", return_value=("bundle", [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert transport.calls[-1]["messages"][-1]["content"].splitlines()[-1] == "5"
        assert paths
        assert not paths[0].exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "question",
        [
            make_real_binary_question(),
            make_real_mc_question(),
            make_real_numeric_question(),
            make_real_date_question().model_copy(update={"page_url": metaculus_url(4001)}),
            make_count_question(4).model_copy(
                update={
                    "open_time": make_real_numeric_question().open_time,
                    "scheduled_resolution_time": make_real_numeric_question().scheduled_resolution_time,
                }
            ),
            on_mantic(make_real_date_question()),
        ],
        ids=["binary", "multiple-choice", "numeric", "date", "mantic-numeric-grid", "mantic-date-grid"],
    )
    async def test_continuation_peers_and_comment(self, question, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        reply = _reply(question)
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        transport = _happy_path_llm()
        transport._responses[0] = response(
            tool_calls=[
                plan_call(
                    gaps=[{"id": "g1", "question": "What is the June 2026 rate?"}],
                    dry_run_forecast={"question_type": "binary", "posterior_prob": 0.98765},
                )
            ]
        )
        transport._responses[-1] = response(content=reply)
        llm_patch, tools_patch = _patch_loop_internals(transport)
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [
            GeneralLlm(model=OPUS_FORECASTER.model),
            GeneralLlm(model="peer-one"),
            GeneralLlm(model="peer-two"),
        ]
        peer_prompts = []

        async def invoke(_self, prompt):
            peer_prompts.append(prompt)
            return reply

        monkeypatch.setattr(GeneralLlm, "invoke", invoke)
        with (
            llm_patch,
            tools_patch,
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[]),
            patch.object(bot._research, "_run_providers_parallel", return_value=("bundle", [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(question)
        assert len(output.predictions) == 3
        markers = [
            record.getMessage() for record in caplog.records if record.getMessage().startswith("MEMBER_FORECAST:")
        ]
        assert sum("forecast_method=continuation" in marker for marker in markers) == 1
        assert sum("forecast_method=single_call" in marker for marker in markers) == 2
        assert transport.calls[-1]["messages"][:-3] == transport.calls[-2]["messages"]
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        assert len(peer_prompts) == 2
        assert all(
            "The unemployment rate was 4.1 percent in June." in prompt and "0.98765" not in prompt
            for prompt in peer_prompts
        )
        assert any(f"Model: {OPUS_FORECASTER.model}" in p.reasoning for p in output.predictions)
        comment = bot._create_comment(question, [output], output.predictions[0].prediction_value, 0, 0)
        research_section = comment.split("# RESEARCH", 1)[1].split("# FORECASTS", 1)[0]
        assert "Agentic Research Findings" in research_section

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["model-mismatch", "revert-switch"])
    async def test_single_call_when_continuation_cannot_be_used(self, reason, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        if reason == "revert-switch":
            monkeypatch.setenv("GAP_FILL_V2_REVERT_TO_TERRA", "true")
        driver = "other/model" if reason == "model-mismatch" else GAP_FILL_V2_FALLBACK_CONFIG.model
        transport = FakeLlm([])
        context = ContinuationContext([], [], transport, driver)
        transcript_body = "transcript-only evidence"
        bundle = "bundle and findings"
        result = ResearchLoopResult(
            driver, "concluded", "findings", f"## Research agent transcript\n\n{transcript_body}", context
        )
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        prompts = []

        async def invoke(_self, prompt):
            prompts.append(prompt)
            return CANNED_BINARY_REASONING

        async def research(_question, time_budget=None):
            return bundle, result

        monkeypatch.setattr(GeneralLlm, "invoke", invoke)
        with patch.object(bot, "run_research_with_loop", research), patch.object(bot, "_get_notepad") as notepad:
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert not transport.calls
        assert bundle in prompts[0]
        assert transcript_body in prompts[0]
        assert transcript_body not in output.research_report
        assert any("forecast_method=single_call" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_loop_result_flows_through_research_orchestrator(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        transport = _happy_path_llm()
        transport._responses[-1] = response(content=CANNED_BINARY_REASONING)
        llm_patch, tools_patch = _patch_loop_internals(transport)
        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        with (
            llm_patch,
            tools_patch,
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[]),
            patch.object(bot._research, "_run_providers_parallel", return_value=("bundle", [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert len(transport.calls) == 4
        assert transport.calls[-1]["messages"][:-1] == transport.calls[-2]["messages"] + [
            transport.calls[-1]["messages"][-3],
            transport.calls[-1]["messages"][-2],
        ]
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        assert "Agentic Research Findings" in output.research_report
