import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from metaculus_bot.backtest.live.report import write_live_report
from metaculus_bot.backtest.manifest import Manifest, ManifestQuestion
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED, STATUS_SESSION_FAILED
from metaculus_bot.backtest.report import ReportInputs, RunData
from metaculus_bot.backtest.run_dir import CallRow


def _read(inputs: ReportInputs) -> dict[str, Any]:
    write_live_report(inputs)
    assert (inputs.output_dir / "report.md").stat().st_size > 0
    return json.loads((inputs.output_dir / "report.json").read_text())


class TestLiveReport:
    @pytest.fixture
    def inputs(self, tmp_path: Path) -> ReportInputs:
        manifest = Manifest("", "", "", "", "", [])
        rows = []
        for qid, qtype, answer, rigor_score in [
            (1, "binary", False, 10),
            (2, "numeric", 53.0, -2),
            (3, "numeric", 9.0, 0),
        ]:
            manifest.questions.append(
                ManifestQuestion(
                    qid,
                    qid,
                    qtype,
                    "",
                    str(qid),
                    "",
                    False,
                    None,
                    str(answer),
                    answer,
                    str(answer),
                    "",
                    "",
                    {},
                    "",
                    0,
                    {},
                    None,
                )
            )
            for arm, score, probability in [
                ("simple", 0, 0.6),
                ("rigor", rigor_score, 0.2),
                ("simple_pre", -1, 0.7),
                ("rigor_pre", -4, 0.8),
            ]:
                rows.append(
                    CallRow(
                        qid,
                        qtype,
                        arm,
                        "haiku",
                        1,
                        STATUS_SCORED,
                        "",
                        score=score,
                        forecast=probability if qtype == "binary" else [0.0, 0.5, 1.0],
                        rung="block",
                        cost_usd=qid / 10,
                        extra={
                            "market_flags": [],
                            "nowcast": False,
                            "wall_s": 10,
                            "tool_calls": 4,
                            "distinct_fetch_urls": ["a", "b"],
                            "cache_hits": 1,
                            "paid_document_reads": 1,
                            "plan_rejections": 0,
                            "conclude_rejections": 0,
                            "findings_banked": 2,
                            "unpriced_calls": {"exa": 1},
                        },
                    )
                )
        return ReportInputs(
            [RunData("bench", manifest, rows)], "rigor", "simple", ("haiku",), None, "mean", None, 0, 0, 0, 42, tmp_path
        )

    def test_paired_scores_and_gains(self, inputs: ReportInputs) -> None:
        accuracy = _read(inputs)["accuracy"]
        expected = (10 * math.log(2) - 2) / 3
        assert accuracy["difference"]["mean"] == pytest.approx(expected)
        assert accuracy["difference"]["median"] == 0
        low, high = accuracy["difference"]["interval_95"]
        assert -2 <= low < expected < high <= 10 * math.log(2) + 1e-12
        assert [q["difference"] for q in accuracy["questions"]] == pytest.approx([10 * math.log(2), -2, 0])
        assert accuracy["by_type"]["numeric"] == {"wins": 0, "losses": 1, "ties": 1}
        assert accuracy["brier"] == pytest.approx({"simple": 0.36, "rigor": 0.04, "difference": -0.32, "n": 1})
        assert accuracy["gain"]["difference"]["mean"] == pytest.approx((13 * math.log(2) + 4) / 3)

    def test_substitution_requires_failed_final_and_scored_pre(self, inputs: ReportInputs) -> None:
        rows = inputs.runs[0].rows
        failed = next(row for row in rows if row.question_id == 2 and row.arm == "rigor")
        failed.status, failed.score, failed.forecast, failed.rung = STATUS_SESSION_FAILED, None, None, None
        failed.extra["failure_cause"] = "timeout"
        report = _read(inputs)
        assert report["process"]["rigor"]["failures"] == {"timeout": 1}
        assert report["accuracy"]["difference"]["n"] == 2
        substituted = report["sensitivity"]["substitute_pre"]
        assert substituted["difference"]["mean"] == pytest.approx((10 * math.log(2) - 4) / 3)
        assert substituted["questions"][1]["substituted"] == ["rigor"]
        rows.remove(next(row for row in rows if row.question_id == 2 and row.arm == "rigor_pre"))
        assert _read(inputs)["sensitivity"]["substitute_pre"]["difference"]["n"] == 2

    def test_flags_exclude_whole_pairs_only_in_sensitivity(self, inputs: ReportInputs) -> None:
        for row in inputs.runs[0].rows:
            if row.question_id == 1:
                row.extra["market_flags"] = [{"market": "example"}]
            if row.question_id == 3:
                row.extra["nowcast"] = True
        report = _read(inputs)
        assert report["accuracy"]["difference"]["n"] == 3
        assert [q["question_id"] for q in report["sensitivity"]["exclude_flagged"]["questions"]] == [2]

    def test_before_resolution(self, inputs: ReportInputs) -> None:
        run = inputs.runs[0]
        run.manifest.questions = [
            replace(q, resolution_parsed=None, resolution_raw="", api_resolution_string=None)
            for q in run.manifest.questions
        ]
        for row in run.rows:
            row.status, row.score = STATUS_FORECAST_EXTRACTED, None
        report = _read(inputs)
        assert report["accuracy"]["status"] == "pending"
        simple = report["process"]["simple"]
        assert simple["sessions"] == simple["completions"] == 3
        assert simple["cost_usd"] == pytest.approx({"mean": 0.2, "median": 0.2})
        assert simple["distinct_fetches"]["mean"] == 2
        assert simple["rungs"] == {"block": 3}
        assert simple["unpriced_calls"] == {"exa": 3}

    def test_shared_briefing_and_partial_scoring(self, inputs: ReportInputs) -> None:
        rows = inputs.runs[0].rows
        rows.append(
            CallRow(
                1,
                "binary",
                "briefing",
                "haiku",
                1,
                "briefing_done",
                "",
                cost_usd=0.5,
                extra={"unpriced_calls": {"asknews": 1}, "market_flags": [], "nowcast": False},
            )
        )
        pending = next(row for row in rows if row.question_id == 1 and row.arm == "simple")
        pending.status, pending.score = STATUS_FORECAST_EXTRACTED, None
        report = _read(inputs)
        assert report["sensitivity"]["substitute_pre"]["difference"]["n"] == 2
        assert report["briefing"]["cost_usd"] == 0.5
        assert report["briefing"]["unpriced_calls"] == {"asknews": 1}
        assert report["process"]["simple"]["sessions"] == 3
