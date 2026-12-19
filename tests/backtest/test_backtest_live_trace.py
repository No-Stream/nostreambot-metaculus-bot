import json
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest
from forecasting_tools import NumericQuestion
from forecasting_tools.data_models.numeric_report import Percentile
from forecasting_tools.data_models.timestamped_predictions import NumericTimestampedDistribution
from litellm import ModelResponse, Usage

from metaculus_bot.backtest.live.trace import Trace
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.research.agentic.types import LoopResult, LoopTelemetry
from tests.agentic_fakes import response
from tests.backtest.backtest_fakes import _question


class TestLiveTrace:
    async def test_records_cache_write_usage(self):
        async def llm(messages, tools):
            return ModelResponse(
                usage=Usage(
                    prompt_tokens=150,
                    completion_tokens=10,
                    prompt_tokens_details={"cached_tokens": 30, "cache_write_tokens": 20},
                )
            )

        trace = Trace()
        await trace.wrap(llm)([], [])
        assert trace.calls[0]["usage"]["tokens"]["cache_write"] == 20

    @pytest.fixture
    def question(self):
        return _question(103, 203, "numeric", "Numeric")

    @pytest.fixture
    def rows(self):
        final = CallRow(
            103,
            "numeric",
            "simple",
            "haiku",
            1,
            "forecast_extracted",
            "",
            forecast=[0.1, 0.5, 0.9],
            stated_percentiles=[[0.1, 20.0], [0.5, 50.0], [0.9, 80.0]],
            extra={
                "metaculus_briefing_lines_dropped": 3,
                "provider_source_hit": True,
                "provider_source_hits": [{"provider": "asknews", "source": "https://example.org"}],
            },
        )
        pre = CallRow(
            103,
            "numeric",
            "simple_pre",
            "haiku",
            1,
            "forecast_extracted",
            "",
            forecast=[0.2, 0.5, 0.8],
            stated_percentiles=[[0.1, 30.0], [0.5, 50.0], [0.9, 70.0]],
        )
        final.reply_text = _numeric_reply(final.stated_percentiles, below=0.04, above=0.005)
        pre.reply_text = _numeric_reply(pre.stated_percentiles, below=0.06, above=0.0)
        return final, pre

    async def test_tools_are_saved_and_rendered_once(self, tmp_path: Path, question, rows):
        trace = Trace()
        research_tools = [{"type": "function", "function": {"name": "search_web", "description": "Search pages"}}]
        continuation_tools = [{"type": "function", "function": {"name": "run_python", "description": "Run code"}}]

        async def llm(messages, tools):
            return response("done")

        wrapped = trace.wrap(llm)
        await wrapped([], research_tools)
        trace.phase = "continuation"
        await wrapped([], continuation_tools)

        trace.write(
            tmp_path,
            question,
            "briefing",
            LoopResult("", LoopTelemetry(), []),
            final=rows[0],
            pre=rows[1],
        )

        tools = json.loads((tmp_path / "tools.json").read_text())
        rendered = (tmp_path / "trace.md").read_text()
        trace_preamble = rendered.split("## assistant", maxsplit=1)[0]
        assert tools == {"research": research_tools, "continuation": continuation_tools}
        briefing_filter = trace_preamble.split("```json", maxsplit=1)[1]
        assert json.loads(briefing_filter.split("```", maxsplit=1)[0])["metaculus_provider_lines_dropped"] == 3
        assert (
            json.loads(briefing_filter.split("```", maxsplit=1)[0])["provider_source_hits"]
            == rows[0].extra["provider_source_hits"]
        )
        assert trace_preamble.count("search_web") == 1
        assert trace_preamble.count("Search pages") == 1
        assert trace_preamble.count("run_python") == 1
        assert trace_preamble.count("Run code") == 1

    def test_peer_snapshot_excludes_production_forecasts(self, tmp_path: Path, question, rows):
        question = question.model_copy(
            update={
                "previous_forecasts": [
                    NumericTimestampedDistribution(
                        timestamp=datetime(2026, 12, 1),
                        timestamp_end=None,
                        declared_percentiles=[
                            Percentile(percentile=0.01, value=10),
                            Percentile(percentile=0.5, value=50),
                            Percentile(percentile=0.99, value=90),
                        ],
                        open_upper_bound=False,
                        open_lower_bound=False,
                        upper_bound=100,
                        lower_bound=0,
                        zero_point=None,
                    )
                ],
                "api_json": {"question": {"my_forecasts": {"latest": {"forecast_values": [0.1, 0.9]}}}},
            }
        )
        Trace().write(
            tmp_path,
            question,
            "briefing",
            LoopResult("", LoopTelemetry(), []),
            final=rows[0],
            pre=rows[1],
        )

        snapshot = json.loads((tmp_path / "peer_inputs.json").read_text())
        assert "previous_forecasts" not in snapshot["question"]
        assert "my_forecasts" not in snapshot["question"]["api_json"]["question"]

    def test_trace_shows_numeric_percentiles_and_tail_probabilities(self, tmp_path: Path, question, rows):
        question = question.model_copy(update={"open_lower_bound": True})
        Trace().write(
            tmp_path,
            question,
            "briefing",
            LoopResult("", LoopTelemetry(), []),
            final=rows[0],
            pre=rows[1],
        )

        trace_text = (tmp_path / "trace.md").read_text()
        parsed_forecasts = json.loads(trace_text.rsplit("```json", maxsplit=1)[1].split("```", maxsplit=1)[0])
        assert parsed_forecasts["forecast"]["declared_percentiles"] == rows[0].stated_percentiles
        assert parsed_forecasts["forecast"]["lower_tail_probability"] == pytest.approx(0.04)
        assert parsed_forecasts["forecast"]["upper_tail_probability"] == pytest.approx(0.005)
        assert parsed_forecasts["pre_forecast"]["declared_percentiles"] == rows[1].stated_percentiles
        assert parsed_forecasts["pre_forecast"]["lower_tail_probability"] == pytest.approx(0.06)
        assert parsed_forecasts["pre_forecast"]["upper_tail_probability"] == pytest.approx(0.0)
        saved_summary = json.loads((tmp_path / "summary.json").read_text())
        assert saved_summary["forecast"] == rows[0].forecast
        assert isinstance(question, NumericQuestion)
        assert isinstance(parsed_forecasts["forecast"], dict)
        assert parsed_forecasts["metaculus_briefing_lines_dropped"] == 3

    def test_trace_omits_signature_and_explains_truncation(self, tmp_path: Path, question, rows):
        signature = "secret-signature"
        marker = "\n[truncated at 120 chars]"
        messages = [
            {
                "role": "assistant",
                "content": "short",
                "reasoning_details": [{"type": "reasoning.text", "text": "Thinking", "signature": signature}],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "fetch-id",
                        "function": {"name": "fetch", "arguments": '{"url":"https://example.org"}'},
                    },
                    {
                        "id": "page-id",
                        "function": {"name": "fetch", "arguments": '{"url":"https://example.org/page"}'},
                    },
                    {
                        "id": "pagination-id",
                        "function": {"name": "fetch", "arguments": '{"url":"https://example.org/page/2"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "fetch-id", "content": f"tool: fetch\nstatus: ok\n\nbody text{marker}"},
            {
                "role": "tool",
                "tool_call_id": "page-id",
                "content": "tool: fetch\nstatus: ok\n\n1 uncitable passages (evidence markup limit)\n"
                f"Evidence: search snippet\n- [ev_1] body text{marker}",
            },
            {
                "role": "tool",
                "tool_call_id": "pagination-id",
                "content": "tool: fetch\nstatus: ok\n\nbody text"
                "[truncated at 9 of 120 chars — call again with start_char=9]",
            },
        ]
        rigor_final = replace(rows[0], arm="rigor")
        Trace().write(
            tmp_path,
            question,
            "briefing",
            LoopResult("", LoopTelemetry(), [], raw_messages=messages),
            final=rigor_final,
            pre=rows[1],
        )

        saved_messages = json.loads((tmp_path / "messages.json").read_text())
        trace_text = (tmp_path / "trace.md").read_text()
        (target,) = re.findall(r"\]\(([^)]+)\)", trace_text.splitlines()[0])
        assert json.loads((tmp_path / target).read_text()) == messages
        assert saved_messages[0]["reasoning_details"][0]["signature"] == signature
        assert signature not in trace_text
        assert "[signature omitted, 16 chars]" in trace_text
        assert "9 of 120 chars]" in trace_text
        assert "11 of 120 chars]" in trace_text
        assert "[truncated at 9 of 120 chars — call again with start_char=9]" in trace_text


def _numeric_reply(percentiles: list[list[float]] | None, *, below: float, above: float) -> str:
    assert percentiles is not None
    values = {str(percentile): value for percentile, value in percentiles}
    return (
        "```json\n"
        + json.dumps(
            {
                "question_type": "numeric",
                "prob_below_lower_bound": below,
                "prob_above_upper_bound": above,
                "declared_percentiles": values,
            }
        )
        + "\n```"
    )
