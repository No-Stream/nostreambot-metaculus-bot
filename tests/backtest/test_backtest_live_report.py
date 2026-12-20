import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import arviz as az
import numpy as np
import pytest

from metaculus_bot.backtest.live.report import write_live_report
from metaculus_bot.backtest.manifest import Manifest, ManifestQuestion
from metaculus_bot.backtest.reply_scoring import STATUS_FORECAST_EXTRACTED, STATUS_SCORED, STATUS_SESSION_FAILED
from metaculus_bot.backtest.report import ReportInputs, RunData
from metaculus_bot.backtest.run_dir import CallRow
from metaculus_bot.performance_analysis import paired_comparison


def synthetic_fit(data: paired_comparison.PairedData, *, seed: int, **kwargs: Any) -> Any:
    rng = np.random.default_rng(seed)
    shape = (4, 1500)
    return az.from_dict(
        {
            "posterior": {
                "effect": rng.normal(data.differences.mean(), 1, shape),
                "sigma": rng.exponential(size=shape),
                "group": rng.normal(size=(*shape, len(data.groups))),
            },
            "sample_stats": {"diverging": np.zeros(shape, dtype=bool)},
        },
        coords={"group_level": list(data.groups)},
        dims={"group": ["group_level"]},
    )


def _read(inputs: ReportInputs) -> dict[str, Any]:
    with patch.object(paired_comparison, "fit_model", synthetic_fit):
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

    def test_new_nowcast_applies_to_archived_rows(self, inputs: ReportInputs) -> None:
        with patch("metaculus_bot.backtest.live.report.RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS", {2}):
            report = _read(inputs)
        assert [q["question_id"] for q in report["sensitivity"]["exclude_flagged"]["questions"]] == [1, 3]

    def test_archived_session_uses_saved_calls(self, inputs: ReportInputs, tmp_path: Path) -> None:
        inputs.runs[0] = replace(inputs.runs[0], run_dir=tmp_path / "original")
        directory = tmp_path / "original/sessions/1/simple"
        directory.mkdir(parents=True)
        calls = [
            {"phase": phase, "usage": {"tokens": {"reasoning": count}}, "cost_usd": 0.01}
            for phase, count in [("research", 17), ("research", 3), ("continuation", 4)]
        ]
        (directory / "llm_calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
        process = _read(inputs)["process"]
        assert process["simple"]["research_reasoning_tokens"]["mean"] == 20
        assert process["simple"]["continuation_reasoning_tokens"]["mean"] == 4
        assert process["rigor"]["research_reasoning_tokens"]["mean"] is None

    def test_before_resolution(self, inputs: ReportInputs) -> None:
        run = inputs.runs[0]
        run.manifest.questions = [
            replace(q, resolution_parsed=None, resolution_raw="", api_resolution_string=None)
            for q in run.manifest.questions
        ]
        for row in run.rows:
            row.status, row.score = STATUS_FORECAST_EXTRACTED, None
            row.usage = {"research": {"reasoning_tokens": 7}, "continuation": {"reasoning_tokens": 3}}
        report = _read(inputs)
        assert report["accuracy"]["status"] == "pending"
        assert report["process"]["simple"]["research_reasoning_tokens"]["mean"] == 7
        assert report["process"]["simple"]["continuation_reasoning_tokens"]["mean"] == 3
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

    def test_missing_pre_and_paired_gains(self, inputs: ReportInputs) -> None:
        rows = inputs.runs[0].rows
        rows.remove(next(r for r in rows if r.arm == "simple_pre" and r.question_id == 2))
        paired = _read(replace(inputs, type_weights={"binary": 3, "numeric": 1}))["accuracy"]["paired"]
        assert paired["simple_gain"]["missing_pre"] == 1
        assert paired["rigor_gain"]["missing_pre"] == 0
        assert paired["final"]["fit"]["group_weights"] == {"binary": 0.75, "numeric": 0.25}
        expected = {
            "final": {"1": 10 * math.log(2), "2": -2, "3": 0},
            "simple_gain": {"1": math.log(2), "3": 1},
            "rigor_gain": {"1": 14 * math.log(2), "2": 2, "3": 4},
            "gain_difference": {"1": 13 * math.log(2), "3": 3},
        }
        for key, values in expected.items():
            fit = paired[key]["fit"]
            assert {r["unit_id"]: r["mean"] for r in fit["influential_units"]} == pytest.approx(values)
            assert 0 <= fit["student_t"]["groups"]["binary"]["p_above_zero"] <= 1

    @pytest.mark.parametrize(
        ("kind", "simple", "rigor", "distance"),
        [
            ("binary", 0.3, 0.7, 0.4),
            ("multiple_choice", [0.2, 0.3, 0.5], [0.4, 0.4, 0.2], 0.3),
            *((q, [0, 0.2, 0.6, 1], [0, 0.5, 0.7, 1], 0.1) for q in ("numeric", "discrete", "date")),
        ],
    )
    def test_distances_without_scores(self, inputs, kind, simple, rigor, distance):
        run = inputs.runs[0]
        run.manifest.questions = [replace(run.manifest.questions[0], qtype=kind, resolution_parsed=None)]
        run.rows[:] = [
            replace(
                r,
                qtype=kind,
                status=STATUS_FORECAST_EXTRACTED,
                score=None,
                forecast=simple if r.arm in ("simple", "simple_pre", "rigor_pre") else rigor,
            )
            for r in run.rows
            if r.question_id == 1
        ]
        result = _read(inputs)["divergence"][kind]
        assert result["final"]["mean"] == pytest.approx(distance)
        assert result["simple"]["mean"] == 0
        assert result["rigor"]["mean"] == pytest.approx(distance)

    def test_failed_diagnostics_abort_report(self, inputs):
        def divergent_fit(*args, **kwargs):
            inference = synthetic_fit(*args, **kwargs)
            inference.sample_stats["diverging"].values[0, 0] = True
            return inference

        with (
            patch.object(paired_comparison, "fit_model", side_effect=divergent_fit) as sample,
            pytest.raises(ValueError, check=lambda _: sample.call_count == 1),
        ):
            write_live_report(inputs)
        assert not (inputs.output_dir / "report.json").exists()

    @pytest.mark.slow
    def test_known_effect(self, inputs: ReportInputs):
        run = inputs.runs[0]
        offsets = np.linspace(-6, 6, 40)
        run.manifest.questions = [replace(run.manifest.questions[1], question_id=i) for i in range(len(offsets))]
        run.rows[:] = [
            replace(r, question_id=i, score=float(4 + offset) if r.arm == "rigor" else 0.0)
            for i, offset in enumerate(offsets)
            for r in run.rows
            if r.question_id == 2 and r.arm in ("simple", "rigor")
        ]
        write_live_report(replace(inputs, mcmc_draws=1500, mcmc_tune=1000, mcmc_chains=4))
        report = json.loads((inputs.output_dir / "report.json").read_text())
        fit = report["accuracy"]["paired"]["final"]["fit"]["student_t"]
        for summary in (fit["effect"], fit["groups"]["numeric"]):
            low, high = summary["interval_95"]
            assert 0 < low < 4 < high
            assert summary["p_above_zero"] > 0.975
