import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from metaculus_bot.backtest.ability_report import prepare_report_ability_data
from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live import runner
from metaculus_bot.backtest.live.estimate import estimate_live
from metaculus_bot.backtest.live.report import leak_free_inputs, write_live_report
from metaculus_bot.backtest.live.runner import LiveDeps, LiveOptions, run_live
from metaculus_bot.backtest.manifest import Manifest, ManifestQuestion, load_manifest, write_manifest
from metaculus_bot.backtest.reply_scoring import STATUS_SCORED
from metaculus_bot.backtest.report import ReportInputs, RunData
from metaculus_bot.backtest.run_dir import CallRow, load_rows, read_run_meta
from metaculus_bot.constants import STATUS_MARKET_EXCLUDED
from metaculus_bot.performance_analysis import paired_comparison
from tests.backtest.test_backtest_live_report import synthetic_fit


def _entry(question_id: int) -> ManifestQuestion:
    return ManifestQuestion(
        question_id,
        question_id,
        "binary",
        f"Question {question_id}",
        str(question_id),
        "",
        False,
        None,
        "yes",
        True,
        "yes",
        "",
        "",
        {},
        "",
        0,
        {},
        None,
    )


def _row(question_id: int, arm: str, score: float) -> CallRow:
    return CallRow(
        question_id,
        "binary",
        arm,
        "haiku",
        1,
        STATUS_SCORED,
        "",
        score=score,
        forecast=0.7 if arm.endswith("pre") else 0.6,
        extra={
            "market_flags": [],
            "nowcast": False,
            "provider_source_hit": question_id == 2,
            "leak_count": int(question_id == 2),
            "wall_s": 1,
            "tool_calls": 1,
            "distinct_fetch_urls": [],
            "cache_hits": 0,
            "paid_document_reads": 0,
            "plan_rejections": 0,
            "conclude_rejections": 0,
            "findings_banked": 0,
            "unpriced_calls": {},
        },
    )


def _inputs(tmp_path: Path) -> ReportInputs:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "confirmed_leaks.json").write_text(json.dumps([1]))
    manifest = Manifest("", "", "", "", "", [_entry(qid) for qid in (1, 2, 3, 4)])
    rows = [
        _row(qid, arm, score)
        for qid in (1, 2, 3)
        for arm, score in (
            ("simple", float(qid)),
            ("rigor", float(qid + 1)),
            ("simple_pre", float(qid)),
            ("rigor_pre", float(qid)),
        )
    ]
    rows.append(
        CallRow(
            4,
            "binary",
            "excluded",
            "haiku",
            1,
            STATUS_MARKET_EXCLUDED,
            "",
            extra={"market_flags": [{"market": "same quantity"}], "nowcast": False},
        )
    )
    return ReportInputs(
        [RunData("run", manifest, rows, run_dir=run_dir)],
        "rigor",
        "simple",
        ("haiku",),
        None,
        "mean",
        None,
        0,
        0,
        0,
        0,
        tmp_path,
    )


def _read(inputs: ReportInputs) -> dict[str, Any]:
    with patch.object(paired_comparison, "fit_model", synthetic_fit):
        write_live_report(inputs)
    return json.loads((inputs.output_dir / "report.json").read_text())


class TestLeakAwareLiveReport:
    def test_optional_ability_fit_uses_only_selected_clean_questions(self, tmp_path):
        inputs = replace(_inputs(tmp_path), question_ids=(1, 2, 4), model_ability=True)
        data, _ = prepare_report_ability_data(leak_free_inputs(inputs))
        assert set(data.rows["question_id"]) == {2}

    def test_confirmed_leak_excludes_pair_from_every_main_accuracy_measure(self, tmp_path: Path) -> None:
        inputs = _inputs(tmp_path)

        report = _read(inputs)

        accuracy = report["accuracy"]
        assert [question["question_id"] for question in accuracy["questions"]] == [2, 3]
        assert accuracy["difference"]["n"] == 2
        for comparison in accuracy["paired"].values():
            assert {r["cluster"] for r in comparison["fit"]["leave_one_cluster_out"]} == {"2", "3"}
        assert report["divergence"]["binary"]["final"]["n"] == 2
        assert accuracy["brier"]["n"] == 2
        assert accuracy["gain"]["difference"]["n"] == 2
        assert report["sensitivity"]["include_confirmed_leaks"]["difference"]["n"] == 3
        assert [
            question["question_id"] for question in report["sensitivity"]["exclude_provider_source_hits"]["questions"]
        ] == [3]
        assert report["process"]["simple"]["sessions"] == 3
        assert report["process"]["rigor"]["sessions"] == 3
        assert report["process"]["simple"]["leak_count"] == 1
        assert report["sensitivity"]["substitute_pre"]["difference"]["n"] == 2
        assert report["sensitivity"]["exclude_flagged"]["difference"]["n"] == 2
        assert report["market_exclusions"] == {"count": 1, "question_ids": [4]}

    def test_no_resolved_questions_keeps_process_rows_and_pending_accuracy(self, tmp_path: Path) -> None:
        inputs = _inputs(tmp_path)
        run = inputs.runs[0]
        run.manifest.questions = [
            replace(entry, resolution_parsed=None, resolution_raw="", api_resolution_string=None)
            for entry in run.manifest.questions
        ]

        report = _read(inputs)

        assert report["accuracy"]["status"] == "pending"
        assert report["process"]["simple"]["sessions"] == 3

    def test_only_excluded_questions_resolved_keeps_accuracy_pending(self, tmp_path: Path) -> None:
        inputs = _inputs(tmp_path)
        run = inputs.runs[0]
        run.manifest.questions = [
            replace(entry, resolution_parsed=None, resolution_raw="", api_resolution_string=None)
            if entry.question_id in (2, 3)
            else entry
            for entry in run.manifest.questions
        ]
        report = _read(inputs)
        assert report["accuracy"]["status"] == "pending"
        assert report["accuracy"]["resolution_counts"] == {"resolved": 0, "clean": 2}

    def test_question_selection_intersects_confirmed_leak_ids(self, tmp_path: Path) -> None:
        inputs = _inputs(tmp_path)
        run_dir = inputs.runs[0].run_dir
        assert run_dir is not None
        (run_dir / "confirmed_leaks.json").write_text(json.dumps([1, 3]))
        selected = replace(inputs, question_ids=(2, 3))

        report = _read(selected)

        assert report["confirmed_leaks"] == {"count": 1, "question_ids": [3]}
        assert [q["question_id"] for q in report["accuracy"]["questions"]] == [2]
        assert [q["question_id"] for q in report["sensitivity"]["include_confirmed_leaks"]["questions"]] == [2, 3]

    async def test_market_screen_records_exclusion_and_skips_sessions(self, tmp_path: Path, monkeypatch) -> None:
        run_dir = tmp_path / "market-run"
        run_dir.mkdir()
        entry = replace(_entry(42), resolution_raw="", resolution_parsed=None, api_resolution_string=None)
        write_manifest(Manifest("", "", "", "", "", [entry]), run_dir / "manifest.json")
        market = {"market": "Arena weekly leaderboard", "relation": "same_quantity_same_date"}
        snapshot = SimpleNamespace(
            question_id=42,
            research="reviewed briefing",
            market_flags=[market],
            spend_usd=0.0,
            unpriced_calls={},
            started_utc="2026-12-18T00:00:00+00:00",
            finished_utc="2026-12-18T00:00:01+00:00",
            flags=lambda: {
                "market_flags": [market],
                "nowcast": False,
                "provider_source_hit": False,
                "briefing_leak_count": 0,
            },
        )

        async def unexpected_session(*args, **kwargs):
            pytest.fail("market-screened questions must not start a session")

        monkeypatch.setattr(runner, "refresh_resolutions", lambda _: {})
        monkeypatch.setattr(runner, "live_question", lambda _: object())
        monkeypatch.setattr(runner, "_reviewed_snapshot", lambda *_, **__: snapshot)
        (run_dir / "briefings" / "42").mkdir(parents=True)
        monkeypatch.setattr(runner, "run_session", unexpected_session)
        monkeypatch.setattr(runner, "estimate_live", lambda *args, **kwargs: {"remaining_usd_by_question": {42: 2.0}})
        monkeypatch.setattr(runner, "install_role_spend_tracker", lambda: None)
        monkeypatch.setattr(runner, "install_key_tracker", lambda: None)
        deps = LiveDeps(Mock(), Mock(), Mock(), time.monotonic)
        options = LiveOptions(RESEARCH_PROTOCOL, None, "low", 10, 1, max_usd_per_question=2)

        assert await run_live(run_dir, options, deps=deps) == 0

        rows = load_rows(run_dir / "calls.jsonl")
        briefing = next(row for row in rows if row.arm == "briefing")
        excluded = next(row for row in rows if row.arm == "excluded")
        assert briefing.cost_usd == 0
        assert excluded.status == STATUS_MARKET_EXCLUDED
        assert excluded.extra["market_flags"] == [market]
        assert excluded.error is not None
        assert "Arena weekly leaderboard" in excluded.error
        assert {row.arm for row in rows} == {"briefing", "excluded"}
        summary = read_run_meta(run_dir)["summary"]
        assert summary[STATUS_MARKET_EXCLUDED] == 1
        assert summary["spent_usd"] == briefing.cost_usd
        plan = estimate_live(load_manifest(run_dir / "manifest.json"), rows, options, calibrate_from=None)
        assert plan["remaining_usd_by_question"] == {}
