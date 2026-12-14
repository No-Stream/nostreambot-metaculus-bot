import json
import logging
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
from metaculus_bot.research.agentic.types import ContinuationContext, ResearchLoopResult
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.workspace import workspace as current_workspace
from scripts.score_ghosts import join_and_score
from scripts.telemetry.markers import parse_log_text
from tests.agentic_fakes import FakeLlm, prior_call, response, tool_call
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
from tests.test_agentic_gap_fill import _fake_tools, _patch_loop_internals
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
        result = ResearchLoopResult(
            OPUS_FORECASTER.model,
            "concluded",
            "A concise research report.",
            "Visible research exchanges.",
            context,
            images,
        )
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
        input_values = (2, 3)
        code = (
            "from pathlib import Path; "
            "print(sum(map(int, next(Path('../inputs').glob('*.csv')).read_text().splitlines())))"
            if with_file
            else "print(2 + 3)"
        )
        transport = FakeLlm(
            [
                response(
                    tool_calls=[prior_call(), tool_call("fetch", "fetch", {"url": "https://example.com/data.csv"})]
                ),
                response(content="The source file is available for the calculation."),
                response(tool_calls=[tool_call("python", "run_python", {"code": code})]),
                response(content=CANNED_BINARY_REASONING),
            ]
        )
        tools = _fake_tools()
        paths = []
        files = []

        async def provider(question):
            workspace = current_workspace.get()
            paths.append(workspace.path)
            body = "\n".join(map(str, input_values)).encode() + b"\n"
            filename = workspace.save("https://example.com/provider.csv", body, "text/csv", filename="data.csv")
            assert filename is not None
            files.append(filename)
            run_cache.clear()
            return "Data attached."

        bot = make_e2e_bot(AggregationStrategy.MEAN, is_benchmarking=False, min_forecasters_to_publish=1)
        bot._forecaster_llms = [GeneralLlm(model=OPUS_FORECASTER.model)]
        with (
            patch("metaculus_bot.research.agentic.loop.build_default_llm_call", return_value=transport),
            patch("metaculus_bot.research.agentic_gap_fill.build_gap_fill_tools", return_value=tools),
            patch.object(bot, "_get_notepad") as notepad,
            patch.object(bot._research, "_select_research_providers", return_value=[(provider, "resolution_source")]),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(make_real_binary_question())
        assert len(output.predictions) == 1
        assert transport.calls[-1]["messages"][-1]["content"].splitlines()[-1] == str(sum(input_values))
        assert files[0] in transport.calls[0]["messages"][1]["content"]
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
    @pytest.mark.parametrize("disclose", [False, True])
    async def test_continuation_peers_and_comment(self, question, disclose, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        reply = _reply(question)
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        monkeypatch.delenv("GAP_FILL_V2_REVERT_TO_TERRA", raising=False)
        question = question.model_copy(
            update={"page_url": question.page_url.split("/questions/")[0] + f"/questions/{question.id_of_post}/"}
        )
        if question.question_type == "binary":
            opening_forecast = json.loads(prior_call().function.arguments)
        else:
            opening_forecast = json.loads(reply.split("```json")[-1].split("```")[0])
        opening_explanation = "PRIVATE_OPENING_EXPLANATION_SENTINEL"
        private_forecast = tool_call(
            "private", "private_forecast", {**opening_forecast, "explanation": opening_explanation}
        )
        initial_probability = opening_forecast.get("posterior_prob")
        partial_value = 0.786543
        if "posterior_prob" in opening_forecast:
            partial_update = {"posterior_prob": partial_value}
        elif "option_probs" in opening_forecast:
            option = next(iter(opening_forecast["option_probs"]))
            partial_update = {"option_probs": {option: partial_value}}
        elif "bin_probs" in opening_forecast:
            label = next(iter(opening_forecast["bin_probs"]))
            partial_update = {"bin_probs": {label: partial_value}}
        elif question.question_type == "numeric":
            percentile = next(iter(opening_forecast["declared_percentiles"]))
            partial_update = {"declared_percentiles": {percentile: partial_value}}
        else:
            partial_update = {"prob_below_lower_bound": partial_value}
        private_update_explanation = "PRIVATE_UPDATE_EXPLANATION_SENTINEL"
        explanation_update = tool_call(
            "explanation-only", "private_forecast", {"explanation": private_update_explanation}
        )
        partial_forecast_update = tool_call("partial", "private_forecast", partial_update)
        evidence = "The monthly figure supersedes the preliminary estimate."
        external_forecast = '> Analyst survey: {"posterior_prob":0.42177}'
        qualitative_implication = "A revised seasonal adjustment could erase the apparent decline."
        final_report = f"{external_forecast}\n{evidence}\n{qualitative_implication}"
        if disclose:
            final_report += f" My private estimate is 38.417%.\n```json\n{private_forecast.function.arguments}\n```"
        revision = "The tracker differs from the news. Check the resolution clause."
        query = "official final series"
        briefing = "News cites a 5% preliminary reading. No base rate is available."
        transport = FakeLlm(
            [
                response(
                    tool_calls=[
                        private_forecast,
                        tool_call("fetch", "fetch", {"url": "https://example.com/labor-release"}),
                    ]
                ),
                response(
                    revision,
                    [tool_call("retry", "search_web", {"query": query}), explanation_update],
                ),
                response(tool_calls=[partial_forecast_update]),
                response(content=final_report),
                response(content=reply),
            ]
        )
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
            patch.object(bot._research, "_run_providers_parallel", return_value=(briefing, [], None)),
        ):
            notepad.return_value = Mock(total_research_reports_attempted=0, total_predictions_attempted=0)
            output = await bot._research_and_make_predictions(question)
        assert len(output.predictions) == 3
        markers = [
            record.getMessage() for record in caplog.records if record.getMessage().startswith("MEMBER_FORECAST:")
        ]
        assert sum("forecast_method=continuation" in marker for marker in markers) == 1
        assert sum("forecast_method=single_call" in marker for marker in markers) == 2
        research_messages = transport.calls[-2]["messages"]
        assert transport.calls[-1]["messages"][: len(research_messages)] == research_messages
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        final_continuation_messages = transport.calls[-1]["messages"]

        private_arguments = [
            json.loads(call["function"]["arguments"])
            for message in final_continuation_messages
            for call in message.get("tool_calls", [])
            if call["function"]["name"] == "private_forecast"
        ]
        assert private_arguments == [
            {**opening_forecast, "explanation": opening_explanation},
            {"explanation": private_update_explanation},
            partial_update,
        ]
        assert len(peer_prompts) == 2
        assert peer_prompts[0] == peer_prompts[1]
        sequence = [
            briefing,
            "https://example.com/labor-release",
            "BLS release: The unemployment rate was 4.1 percent in June.",
            revision,
            query,
            "result: BLS release found",
            evidence,
            qualitative_implication,
        ]
        assert external_forecast in output.research_report
        assert qualitative_implication in output.research_report
        assert all(external_forecast in prompt for prompt in peer_prompts)
        assert all(qualitative_implication in prompt for prompt in peer_prompts)
        for private_content in (opening_explanation, private_update_explanation, str(partial_value)):
            assert private_content not in output.research_report
            assert all(private_content not in prompt for prompt in peer_prompts)
        if disclose:
            assert final_report in [message.get("content") for message in final_continuation_messages]
            payload = private_forecast.function.arguments
            assert payload not in output.research_report
            assert all(payload not in prompt for prompt in peer_prompts)
            assert "38.417%" not in output.research_report
            assert all("38.417%" not in prompt for prompt in peer_prompts)
        for prompt in peer_prompts:
            positions = [prompt.index(value) for value in sequence]
            assert positions == sorted(positions)
            assert all(prompt.count(value) == 1 for value in sequence)
        parsed = parse_log_text(
            caplog.text, run_id="run", workflow="test", artifact="archive", run_date="2026-12-11", log_file="test"
        )
        (pre,) = parsed["ghost_pre_json"]
        assert pre["qid"] == question.id_of_post
        pre_payload = json.loads(pre["forecast_json"])
        assert opening_explanation not in pre["forecast_json"]
        assert private_update_explanation not in pre["forecast_json"]
        assert str(partial_value) not in pre["forecast_json"]
        if question.question_type == "binary":
            assert pre_payload["prob"] == initial_probability
            assert all(str(initial_probability) not in prompt for prompt in peer_prompts)
            record = {
                "post_id": question.id_of_post,
                "question_id": question.id_of_question,
                "type": "binary",
                "resolution_parsed": True,
                "our_prob_yes": 0.5,
            }
            summary = join_and_score([], [], [record], pre_ghosts=[pre], member_forecasts=parsed["member_forecast"])
            assert summary["opus_continuation"]["n_paired"] == 1
        assert any(
            message["role"] == "assistant" and message.get("content") for message in transport.calls[-1]["messages"]
        )
        comment = bot._create_comment(question, [output], output.predictions[0].prediction_value, 0, 0)
        assert comment.count(evidence) == 1
        assert comment.count(qualitative_implication) == 1
        assert opening_explanation not in comment
        assert private_update_explanation not in comment
        assert str(partial_value) not in comment
        assert "38.417%" not in comment
        assert "https://example.com/labor-release" not in comment

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["model-mismatch", "revert-switch"])
    async def test_single_call_when_continuation_cannot_be_used(self, reason, monkeypatch, caplog):
        caplog.set_level(logging.INFO)
        if reason == "revert-switch":
            monkeypatch.setenv("GAP_FILL_V2_REVERT_TO_TERRA", "true")
        driver = "other/model" if reason == "model-mismatch" else GAP_FILL_V2_FALLBACK_CONFIG.model
        transport = FakeLlm([])
        context = ContinuationContext([], [], transport, driver)
        transcript_body = "The source confirmed the latest reported value."
        final_report = "The current source supports the reported estimate."
        bundle = "initial research briefing"
        result = ResearchLoopResult(driver, "completed", final_report, transcript_body, context)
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
        assert prompts
        assert prompts[0].strip()
        assert output.research_report.strip()
        assert any("forecast_method=single_call" in record.getMessage() for record in caplog.records)

    @pytest.mark.asyncio
    async def test_loop_result_flows_through_research_orchestrator(self, monkeypatch):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        monkeypatch.delenv("GAP_FILL_ENABLED", raising=False)
        final_report = "The source confirms the current unemployment rate."
        transport = FakeLlm(
            [
                response(
                    tool_calls=[
                        prior_call(),
                        tool_call("fetch", "fetch", {"url": "https://example.com/labor-release"}),
                    ]
                ),
                response(content=final_report),
                response(content=CANNED_BINARY_REASONING),
            ]
        )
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
        assert len(transport.calls) == 3
        research_messages = transport.calls[-2]["messages"]
        assert transport.calls[-1]["messages"][: len(research_messages)] == research_messages
        assert transport.calls[-1]["tools"] == transport.calls[0]["tools"]
        assert output.research_report.strip()
