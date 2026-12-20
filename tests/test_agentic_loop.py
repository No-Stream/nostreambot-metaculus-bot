import logging

import pytest

from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.protocol import _parse_dry_run_forecast
from tests.agentic_fakes import FakeLlm
from tests.agentic_fakes import loop_config as _config
from tests.agentic_fakes import response as _response


class TestParseDryRunForecast:
    """Check the forecast payload produced for each question type."""

    def test_multiple_choice_formats_sorted_option_probs(self) -> None:
        raw = (
            "analysis\n```json\n"
            '{"question_type": "multiple_choice", "option_probs": {"Zeta": 0.5, "Alpha": 0.3, "Mid": 0.2}}'
            "\n```"
        )

        payload = _parse_dry_run_forecast(raw)

        assert payload == {"qtype": "multiple_choice", "option_probs": {"Zeta": 0.5, "Alpha": 0.3, "Mid": 0.2}}

    def test_numeric_reports_median(self) -> None:
        raw = (
            "analysis\n```json\n"
            '{"question_type": "numeric", "declared_percentiles": {"0.1": 10.0, "0.5": 20.5, "0.9": 30.0}}'
            "\n```"
        )

        payload = _parse_dry_run_forecast(raw)

        assert payload == {
            "qtype": "numeric",
            "declared_percentiles": {0.1: 10.0, 0.5: 20.5, 0.9: 30.0},
            "median": 20.5,
            "prob_below_lower_bound": None,
            "prob_above_upper_bound": None,
        }

    def test_unparseable_text_reports_no_forecast(self) -> None:
        assert _parse_dry_run_forecast("no structured block here") is None

    @pytest.mark.parametrize(
        ("qtype", "block"),
        [
            ("numeric", '{"question_type":"numeric","declared_percentiles":{"0.1":10.0,"0.5":20.5,"0.9":30.0}}'),
            ("multiple_choice", '{"question_type":"multiple_choice","option_probs":{"Blue":0.3,"Red":0.7}}'),
            ("binary", '{"question_type":"binary","posterior_prob":0.42}'),
        ],
    )
    def test_no_qtype_mismatch_warnings_on_declared_block(
        self, caplog: pytest.LogCaptureFixture, qtype: str, block: str
    ) -> None:
        """Regression (BUG 2): the probe used to try all three qtypes, tripping
        the shared parser's question_type-mismatch WARN for the non-matching
        ones (5 spurious WARNs/run). Reading the declared type first parses only
        the matching type — zero mismatch WARNs on the expected path."""
        caplog.set_level(logging.WARNING, logger="metaculus_bot.structured_output_schema")

        payload = _parse_dry_run_forecast(f"analysis\n```json\n{block}\n```")

        assert payload is not None
        assert payload["qtype"] == qtype
        mismatch_warns = [r for r in caplog.records if "question_type mismatch" in r.getMessage()]
        assert mismatch_warns == []


@pytest.mark.asyncio
class TestTransportReplay:
    @pytest.mark.parametrize("field", ["reasoning_details", "thinking_blocks"])
    async def test_provider_thinking_and_tool_arguments_survive_next_turn(self, field: str) -> None:
        signed = [{"type": "reasoning.text", "text": "thinking", "signature": "signed.value"}]
        original_call = {
            "id": "toolu_original",
            "type": "function",
            "function": {"name": "private_forecast", "arguments": '{ "gaps": [{"id":"g1", "question":"Why?"}] }'},
        }
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [original_call],
                        "provider_specific_fields": {field: signed},
                    }
                }
            ],
            "usage": {"prompt_tokens_details": {"cached_tokens": 12, "cache_write_tokens": 34}},
        }
        fake = FakeLlm([response, _response("finished")])
        result = await run_agentic_loop("system", "user", [], _config(), llm_call=fake)
        replay = fake.calls[1]["messages"][2]
        assert replay == {"role": "assistant", "content": None, "tool_calls": [original_call], field: signed}
        assert result.continuation_context is not None
        assert result.continuation_context.messages[2] == replay
        assert field not in result.transcript[2]
        assert result.transcript[2]["tool_calls"] == [original_call]
        assert result.telemetry.cache_read_tokens == 12
        assert result.telemetry.cache_write_tokens == 34
