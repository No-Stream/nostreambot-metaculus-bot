from metaculus_bot.research.agentic.loop import run_agentic_loop
from tests.agentic_fakes import FakeLlm, loop_config, response, tool_call


class TestPrivateForecastExtraKeys:
    async def test_numeric_forecast_drops_discrete_bin_probs_and_names_them(self) -> None:
        dry_run = {
            "question_type": "numeric",
            "bin_probs": {
                "0": 0.42,
                "1": 0.25,
                "2": 0.17,
                "3": 0.08,
                "4": 0.04,
                "5": 0.02,
                "6": 0.01,
                "7": 0.005,
                "8": 0.003,
                "9": 0.001,
                "10": 0.001,
            },
            "explanation": "Initial dry-run from briefing only.",
            "declared_percentiles": {
                "0.01": 0.0,
                "0.025": 0.0,
                "0.05": 0.0,
                "0.1": 0.0,
                "0.2": 0.0,
                "0.4": 0.0,
                "0.5": 1.0,
                "0.6": 1.0,
                "0.8": 2.0,
                "0.9": 3.0,
                "0.95": 4.0,
                "0.975": 5.0,
                "0.99": 6.0,
            },
        }
        llm = FakeLlm([response(tool_calls=[tool_call("forecast", "private_forecast", dry_run)]), response("Report")])

        result = await run_agentic_loop("system", "brief", [], loop_config(), llm_call=llm)

        assert result.telemetry.pre_forecast == "recorded"
        assert result.pre_research_forecast is not None
        assert result.pre_research_forecast["declared_percentiles"]["0.5"] == 1.0
        assert "bin_probs" not in result.pre_research_forecast
        tool_result = next(message["content"] for message in result.raw_messages if message["role"] == "tool")
        assert "bin_probs" in tool_result
