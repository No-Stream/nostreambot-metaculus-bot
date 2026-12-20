import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from metaculus_bot.backtest import cli
from metaculus_bot.backtest.live import leak_audit
from metaculus_bot.backtest.live.leak_audit import audit_run
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.backtest.manifest import ManifestQuestion
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.agentic_fakes import tool_spec
from tests.backtest.backtest_fakes import _question

QUESTION = "What will be the lowest temperature at Summit, Greenland during December 2026?"
EXA_FORECAST = """### What will be the lowest temperature at Summit, Gre | Forecasting Agent
URL: https://forecast.agenticlearning.ai/metaculus/558
Highlights:
-55.0 Submitted p50"""
METACULUS_FORECAST = """### What will be the lowest temperature at Summit, Greenland during December 2026?
URL: https://www.metaculus.com/questions/46761/
Latest estimate -55.3 °C"""


def _write_run(directory: Path) -> Path:
    question = _question(47018, 46761, "binary", QUESTION).model_copy(
        update={
            "page_url": "https://www.metaculus.com/questions/46761/summit-temperature/",
            "resolution_criteria": "Use the archived record at https://www.metaculus.com/questions/46761/summit-temperature/.",
            "fine_print": "The detailed grading notes are at https://www.metaculus.com/questions/46761/summit-temperature/.",
        }
    )
    entry = ManifestQuestion(
        question_id=47018,
        post_id=46761,
        qtype="binary",
        title=QUESTION,
        event_key="summit-temperature",
        archive_timestamp="2026-12-18T00:00:00Z",
        after_release=True,
        n_options=None,
        resolution_raw="",
        resolution_parsed=None,
        api_resolution_string=None,
        resolution_criteria=question.resolution_criteria or "",
        fine_print=question.fine_print or "",
        question_json=question.to_json(),
        research_sha256="",
        research_chars=0,
        production_forecast={},
        production_spot_peer_score=None,
    )
    (directory / "briefings" / "47018" / "workspace").mkdir(parents=True)
    (directory / "sessions" / "47018" / "simple").mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps({"questions": [asdict(entry)]}))
    (directory / "briefings" / "47018" / "briefing.md").write_text(
        "## Web Research (Native Search)\n\nCrowd estimate: Metaculus community median was -55.3 °C.\n\n"
        "## Prediction Market Snapshot\n\n| Manifold | unrelated market | 0.42 |\n"
    )
    (directory / "sessions" / "47018" / "simple" / "messages.json").write_text(
        json.dumps(
            [
                {"role": "tool", "name": "search_web", "content": EXA_FORECAST},
                {"role": "tool", "name": "search_web", "content": METACULUS_FORECAST},
                {
                    "role": "tool",
                    "name": "search_news",
                    "content": "A related news article describes the Summit station's weather record.",
                },
                {
                    "role": "assistant",
                    "content": "The Metaculus community median was -55.3 °C.",
                },
                {
                    "role": "tool",
                    "name": "fetch",
                    "tool_call_id": "blocked-read",
                    "content": "tool: fetch\nstatus: blocked\nMetaculus Latest estimate -55.3 °C",
                },
                {"role": "user", "content": QUESTION},
            ]
        )
    )
    (directory / "sessions" / "47018" / "simple" / "tool_events.jsonl").write_text(
        json.dumps({"call_id": "blocked-read", "name": "fetch", "status": "blocked"}) + "\n"
    )
    return directory


class TestLiveLeakAudit:
    @pytest.fixture
    def run_dir(self, tmp_path: Path) -> Path:
        return _write_run(tmp_path / "run")

    def test_reports_briefing_and_delivered_tool_leaks(self, run_dir: Path) -> None:
        report = audit_run(run_dir)

        findings = report["deterministic_findings"]
        locations = [finding["location"] for finding in findings]
        assert any("briefing" in location for location in locations)
        assert sum("messages.json" in location for location in locations) >= 2
        assert any(finding["rule"] == "url" for finding in findings)
        assert any("community median" in finding["text"].casefold() for finding in findings)
        assert all(not location.endswith("#4") for location in locations)
        assert not any("unrelated market" in finding["text"] for finding in findings)
        assert report["summary"]["questions_with_deterministic_hits"] == 1

    def test_deterministic_rules_skip_researcher_authored_text(self, run_dir: Path) -> None:
        messages_path = run_dir / "sessions/47018/simple/messages.json"
        messages = json.loads(messages_path.read_text())
        messages.append(
            {
                "role": "assistant",
                "content": "When Metaculus checks it, on or after 1 January 2027, the criteria resolve it.",
            }
        )
        messages_path.write_text(json.dumps(messages))

        report = audit_run(run_dir)

        assert not any(
            finding["unit"] == "researcher_text" and "1 January 2027" in finding["text"]
            for finding in report["deterministic_findings"]
        )
        assert any(finding["unit"] == "tool_reply" for finding in report["deterministic_findings"])
        assert any(lead["location"].endswith("#3") for lead in report["researcher_leads"])

    def test_splits_three_hash_provider_headings(self, run_dir: Path) -> None:
        briefing = run_dir / "briefings/47018/briefing.md"
        briefing.write_text(
            "### News Articles (AskNews)\nNews evidence.\n\n---\n\n### Web Research (Native Search)\nSearch evidence."
        )

        units = leak_audit._briefing_units(run_dir, 47018)

        assert [unit["provider"] for unit in units] == ["asknews", "native_search"]
        assert [unit["text"].splitlines()[-1] for unit in units] == ["News evidence.", "Search evidence."]

    def test_question_lines_and_urls_including_fine_print_are_protected(self, run_dir: Path) -> None:
        question_url = "https://www.metaculus.com/questions/46761/summit-temperature/"
        question_line = "Metaculus community estimate for the Summit question?"
        fine_print = "The detailed grading notes are at https://www.metaculus.com/questions/46761/summit-temperature/."
        question = _question(47018, 46761, "binary", question_line).model_copy(
            update={
                "page_url": question_url,
                "resolution_criteria": f"Use the archived record at {question_url}.",
                "fine_print": fine_print,
            }
        )
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["questions"][0].update(
            title=question_line,
            resolution_criteria=question.resolution_criteria,
            fine_print=question.fine_print,
            question_json=question.to_json(),
        )
        manifest_path.write_text(json.dumps(manifest))
        briefing = run_dir / "briefings/47018/briefing.md"
        briefing.write_text(
            "### News Articles (AskNews)\n"
            f"{question_line}\n"
            f"{question_url}\n"
            f"{fine_print}\n"
            "A neutral station record is available."
        )

        report = audit_run(run_dir)

        assert not any(finding["unit"] == "briefing" for finding in report["deterministic_findings"])
        assert report["provider_source_hits"] == []

    def test_paid_pass_only_includes_reviewed_briefing_with_a_finished_session_row(self, run_dir: Path) -> None:
        review = run_dir / "briefings/47018/redaction_review.json"
        review.write_text(json.dumps({"status": "reviewed"}))
        calls_path = run_dir / "calls.jsonl"

        def locations() -> list[str]:
            _, titles = leak_audit._inputs(run_dir)
            _, planned = leak_audit._plan(run_dir, titles)
            return [call.extra["location"] for call, _ in planned]

        def set_row(status: str) -> None:
            calls_path.write_text(
                json.dumps(
                    {
                        "question_id": 47018,
                        "qtype": "binary",
                        "arm": "simple",
                        "model": "haiku",
                        "draw": 1,
                        "status": status,
                        "prompt_sha256": "",
                    }
                )
                + "\n"
            )

        assert not any("briefings/47018/briefing.md" in location for location in locations())
        assert any("messages.json" in location for location in locations())

        set_row("pending")
        assert not any("briefings/47018/briefing.md" in location for location in locations())

        set_row("forecast_extracted")
        review.write_text(json.dumps({"status": "pending"}))
        assert not any("briefings/47018/briefing.md" in location for location in locations())

        review.write_text(json.dumps({"status": "reviewed"}))
        assert any("briefings/47018/briefing.md" in location for location in locations())

    def test_free_cli_reports_without_spend_flags(self, run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
        args = cli.parse_args(["live-leak-audit", "--run-dir", str(run_dir)])
        assert args.llm_pass is False
        assert cli.main(["live-leak-audit", "--run-dir", str(run_dir)]) == 1
        assert json.loads(capsys.readouterr().out)["summary"]["questions_with_deterministic_hits"] == 1

    def test_free_cli_preserves_saved_paid_findings(self, run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
        artifact = run_dir / "leak_audit.json"
        artifact.write_text(json.dumps({"llm_audit": {"findings": [{"question_id": 47018}]}}))

        cli.main(["live-leak-audit", "--run-dir", str(run_dir)])

        assert json.loads(artifact.read_text())["llm_audit"]["findings"] == [{"question_id": 47018}]
        capsys.readouterr()

    def test_free_audit_detects_new_units_after_paid_review(self, run_dir: Path, monkeypatch, capsys) -> None:
        async def reviewed(directory, budget):
            _, titles = leak_audit._inputs(directory)
            _, planned = leak_audit._plan(directory, titles)
            return {
                "findings": [],
                "audited_units": [
                    {"location": call.extra["location"], "prompt": call.messages[0]["content"]} for call, _ in planned
                ],
            }

        monkeypatch.setattr(cli, "run_llm_audit", reviewed)
        cli.main(["live-leak-audit", "--run-dir", str(run_dir), "--llm-pass", "--budget-usd", "1", "--i-accept-spend"])
        path = run_dir / "sessions/47018/simple/messages.json"
        messages = json.loads(path.read_text())
        messages.append({"role": "tool", "name": "fetch", "content": "new evidence"})
        path.write_text(json.dumps(messages))
        assert cli.main(["live-leak-audit", "--run-dir", str(run_dir)]) == 1
        result = json.loads((run_dir / "leak_audit.json").read_text())
        assert any(location.endswith("#6#chunk-0") for location in result["llm_audit"]["unaudited_locations"])
        capsys.readouterr()

    @pytest.mark.parametrize(
        "extra",
        [
            ["--llm-pass"],
            ["--llm-pass", "--budget-usd", "1"],
            ["--budget-usd", "1", "--i-accept-spend"],
        ],
    )
    def test_llm_audit_requires_opt_in_and_budget_pair(self, extra: list[str]) -> None:
        with pytest.raises(SystemExit) as error:
            cli.parse_args(["live-leak-audit", "--run-dir", "unused", *extra])
        assert error.value.code == 2

    @pytest.mark.asyncio
    async def test_paid_pass_prices_all_units_and_uses_mocked_low_effort_calls(
        self, run_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = run_dir / "sessions/47018/simple/messages.json"
        messages = json.loads(path.read_text())
        messages.extend(
            [
                {"role": "tool", "name": "private_forecast", "content": "Recorded"},
                {"role": "tool", "name": "run_python", "content": "Continuation measurement"},
            ]
        )
        path.write_text(json.dumps(messages))
        (run_dir / "briefings/47018/redaction_review.json").write_text(json.dumps({"status": "reviewed"}))
        (run_dir / "calls.jsonl").write_text(
            json.dumps(
                {
                    "question_id": 47018,
                    "qtype": "binary",
                    "arm": "simple",
                    "model": "haiku",
                    "draw": 1,
                    "status": "forecast_extracted",
                    "prompt_sha256": "",
                }
            )
            + "\n"
        )
        seen = []

        async def fake_sync_call(model, keys, call):
            seen.append((model, keys, call))
            return SimpleNamespace(
                pricing_error=None,
                reply=SimpleNamespace(
                    text=json.dumps({"leaked": len(seen) == 1, "evidence": "forecast text"}),
                    charged_usd=0.001,
                    tokens=SimpleNamespace(prompt=1, completion=1),
                ),
            )

        monkeypatch.setattr(leak_audit, "load_keys", lambda models: object())
        monkeypatch.setattr(leak_audit, "sync_call", fake_sync_call)
        result = await leak_audit.run_llm_audit(run_dir, budget_usd=1)

        assert result["calls"] == len(seen) == 7
        assert result["findings"][0]["question_id"] == 47018
        assert result["spent_usd"] == pytest.approx(0.007)
        assert all(model.reasoning == {"effort": "low"} for model, _, _ in seen)
        locations = [call.extra["location"].split("#chunk-")[0] for _, _, call in seen]
        assert {path for path in locations if "messages.json" in path} == {
            f"sessions/47018/simple/messages.json#{i}" for i in (0, 1, 2, 4, 6, 7)
        }
        briefing = (run_dir / "briefings/47018/briefing.md").read_text()
        assert any(briefing in call.messages[0]["content"] for _, _, call in seen)
        assert audit_run(run_dir)["llm_pass_estimated_calls"] == len(seen)

    @pytest.mark.asyncio
    async def test_paid_pass_refuses_before_any_call_when_estimate_exceeds_budget(
        self, run_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        monkeypatch.setattr(leak_audit, "load_keys", lambda models: object())
        monkeypatch.setattr(leak_audit, "sync_call", lambda *args: calls.append(args))

        with pytest.raises(ValueError, match=r"[$][0-9.]+.*[$][0-9.]+"):
            await leak_audit.run_llm_audit(run_dir, budget_usd=1e-12)
        assert calls == []


class TestAuditWorkspace:
    async def test_workspace_is_scanned_by_both_audits(self, tmp_path, monkeypatch):
        run_dir = _write_run(tmp_path / "run")
        (run_dir / "briefings/47018/redaction_review.json").write_text(json.dumps({"status": "reviewed"}))
        (run_dir / "calls.jsonl").write_text(
            json.dumps(
                {
                    "question_id": 47018,
                    "qtype": "binary",
                    "arm": "simple",
                    "model": "haiku",
                    "draw": 1,
                    "status": "forecast_extracted",
                    "prompt_sha256": "",
                }
            )
            + "\n"
        )
        before = audit_run(run_dir)
        for directory in ("briefings/47018", "sessions/47018/simple"):
            workspace_dir = run_dir / directory / "workspace"
            workspace_dir.mkdir(exist_ok=True)
            (workspace_dir / "data.txt").write_text("1 2 3 4 5\n" * 10000 + EXA_FORECAST)
        after = audit_run(run_dir)
        assert after["llm_pass_estimate_usd"] > before["llm_pass_estimate_usd"]
        assert after["llm_pass_estimated_calls"] > before["llm_pass_estimated_calls"]
        hits = {hit["location"] for hit in after["deterministic_findings"] if hit["unit"] == "workspace_text"}
        assert len(hits) == 2

        async def review(model, keys, call):
            content = call.messages[0]["content"]
            leaked = EXA_FORECAST in content and "/workspace/" in call.extra["location"]
            return SimpleNamespace(
                pricing_error=None,
                reply=SimpleNamespace(
                    text=json.dumps({"leaked": leaked, "evidence": "forecast" if leaked else ""}),
                    charged_usd=0.001,
                    tokens=SimpleNamespace(prompt=1, completion=1),
                ),
            )

        monkeypatch.setattr(leak_audit, "load_keys", lambda models: object())
        monkeypatch.setattr(leak_audit, "sync_call", review)
        audited = await leak_audit.run_llm_audit(run_dir, 1)
        assert {finding["location"].split("#chunk-")[0] for finding in audited["findings"]} == hits

    async def test_later_page_of_download_survives_session_cleanup(self, tmp_path):
        run_dir = _write_run(tmp_path / "run")
        before = audit_run(run_dir)
        gate = LeakGate(QUESTION, run_dir / "sessions/47018/simple")
        ws = PythonWorkspace(tmp_path / "arm")
        token = workspace.set(ws)
        try:
            url = "https://example.org/temperatures"
            name = ws.publish(url, b"First measurement.\nCrowd odds 71%\nLater measurement.", "text/plain")
            outcome = ToolOutcome(content_markdown="First measurement.", local_file=name)
            await gate.wrap(tool_spec("fetch", AsyncMock(return_value=outcome))).handler(url=url)
        finally:
            workspace.reset(token)
            await ws.aclose()
        report = audit_run(run_dir)
        assert report["scanned_units"] == before["scanned_units"] + 1
        files = list((run_dir / "sessions/47018/simple/workspace").rglob("*.txt"))
        assert [path.read_text() for path in files] == ["First measurement.\nLater measurement."]


class TestReviewerDecision:
    def test_reads_fenced_and_bare_objects(self) -> None:
        fenced = 'Looks clean.\n```json\n{"leaked": false, "evidence": ""}\n```'
        bare = 'Verdict: {"leaked": true, "evidence": "Latest estimate -55.3"} done'
        assert leak_audit._decision(fenced) == {"leaked": False, "evidence": ""}
        assert leak_audit._decision(bare) == {"leaked": True, "evidence": "Latest estimate -55.3"}

    def test_raises_without_an_object(self) -> None:
        with pytest.raises(ValueError, match="no JSON object"):
            leak_audit._decision("I cannot tell.")
