import json
import logging
from contextlib import nullcontext
from unittest.mock import patch

import pytest

from metaculus_bot import cli
from metaculus_bot.aggregation_strategies import AggregationStrategy
from metaculus_bot.research.agentic.types import LoopTelemetry
from metaculus_bot.research.agentic_gap_fill import GapFillResult
from metaculus_bot.run_status import RUN_STATUS
from scripts import forecast_run_summary
from scripts.telemetry.markers import parse_log_text
from tests.pipeline_test_helpers import make_e2e_bot, make_real_binary_question
from tests.test_run_status_integration import _record_successful_model_and_publication_counts, _render_runtime_status


class TestGapFillStatus:
    @pytest.fixture(autouse=True)
    def reset_status(self):
        RUN_STATUS.reset(stage="runtime")
        yield
        RUN_STATUS.reset()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("case", ["recovered", "completed", "absent"])
    async def test_replay(self, case, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv("GAP_FILL_V2_ENABLED", "true")
        bot = make_e2e_bot(AggregationStrategy.MEAN)
        aborted = case == "absent"
        errors = {"yahoo_history": ["sqlite_cache_locked"]}
        telemetry = LoopTelemetry(
            stop_reason="empty" if aborted else "report",
            error=None,
            tool_errors={} if case == "recovered" else errors,
        )
        replay = GapFillResult(
            findings="" if aborted else "report",
            telemetry=telemetry,
            completed=not aborted,
        )
        with patch("metaculus_bot.research.agentic_gap_fill.run_gap_fill_v2", return_value=replay):
            await bot._research._run_gap_fill_passes(
                make_real_binary_question(47419), "brief", fast_path=False, time_budget=None
            )
        _record_successful_model_and_publication_counts()
        RUN_STATUS.record_degradation_snapshot(bot._degradation_snapshot())
        with pytest.raises(SystemExit) if aborted else nullcontext() as exit_info:
            cli._report_degradation_and_exit(
                bot,
                report_summary_error=None,
                donated_below_floor=False,
                fall_cup_reminder=False,
                mantic_tournament_stale=False,
            )
        if aborted:
            assert exit_info is not None
            assert exit_info.value.code == 1
        with caplog.at_level(logging.INFO, logger="metaculus_bot.run_status"):
            RUN_STATUS.write(tmp_path / "status.json")
        events = parse_log_text(
            caplog.text, run_id="50271962057", workflow="test", artifact="", run_date="", log_file=""
        )
        (record,) = events["run_status_json"]
        status = json.loads((tmp_path / "status.json").read_text())
        assert json.loads(record["payload"]) == status
        assert status["outcome"] == ("degraded" if aborted else "clean")
        result, summary, output = _render_runtime_status(tmp_path, bot_outcome="failure" if aborted else "success")
        assert result.returncode == 0
        assert summary.stat().st_size > 0
        if case == "recovered":
            assert not status["causes"]
            return
        (cause,) = status["causes"]
        assert cause["question_id"] == 47419
        assert cause["tool_errors"] == errors
        assert cause["error_type"] == ("gap_fill_tool_failure" if aborted else "gap_fill_degraded")
        assert "private" not in json.dumps(status)
        assert "47419" in summary.read_text()
        assert output.read_text().strip() == (
            "title=Published OK; gap-fill tool failure before report (Yahoo Finance SQLite cache lock)"
            if aborted
            else "title=Published OK; gap-fill degraded (Yahoo Finance SQLite cache lock)"
        )

    def test_old_counter_only_status(self):
        RUN_STATUS.record_legacy_cause("gap_fill_v2", error_type="provider_failure", affected=1)
        RUN_STATUS.set_outcome("degraded")
        parsed = forecast_run_summary._parse_status(RUN_STATUS.payload())
        assert parsed.causes[0].error_type == "provider_failure"

    def test_mixed_questions_keep_tool_errors_private_and_separate(self):
        RUN_STATUS.record_gap_fill(1, LoopTelemetry(tool_errors={"fetch": ["ReadError"]}), completed=True, errors=0)
        RUN_STATUS.record_gap_fill(2, LoopTelemetry(tool_errors={"private": ["private"]}), completed=False, errors=1)
        RUN_STATUS.set_outcome("degraded")
        payload = RUN_STATUS.payload()
        assert "private" not in json.dumps(payload)
        status = forecast_run_summary._parse_status(payload)
        assert [(cause.question_id, cause.tool_errors) for cause in status.causes] == [
            (1, (("fetch", "ReadError"),)),
            (2, (("unknown", "unknown"),)),
        ]
        assert forecast_run_summary._primary_cause(status) == status.causes[1]

    @pytest.mark.parametrize(
        "error_type",
        [
            "ValidationError",
            "ClientError",
            "ClientConnectorError",
            "ClientOSError",
            "ClientResponseError",
            "ClientPayloadError",
            "ServerDisconnectedError",
            "ServerTimeoutError",
        ],
    )
    def test_tool_handler_errors_keep_their_safe_types(self, error_type):
        RUN_STATUS.record_gap_fill(
            1,
            LoopTelemetry(tool_errors={"fetch": [error_type]}),
            completed=False,
            errors=1,
        )

        parsed = forecast_run_summary._parse_status(RUN_STATUS.payload())

        assert parsed.causes[0].tool_errors == (("fetch", error_type),)
