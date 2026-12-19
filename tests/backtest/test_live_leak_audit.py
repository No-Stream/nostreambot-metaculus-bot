import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from metaculus_bot.backtest import cli
from metaculus_bot.backtest.live import leak_audit
from metaculus_bot.backtest.live.leak_audit import audit_run
from metaculus_bot.backtest.live.leak_gate import LeakGate
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.workspace import PythonWorkspace, workspace
from tests.agentic_fakes import tool_spec

QUESTION = "What will be the lowest temperature at Summit, Greenland during December 2026?"
EXA_FORECAST = """### What will be the lowest temperature at Summit, Gre | Forecasting Agent
URL: https://forecast.agenticlearning.ai/metaculus/558
Highlights:
-55.0 Submitted p50"""
METACULUS_FORECAST = """### What will be the lowest temperature at Summit, Greenland during December 2026?
URL: https://www.metaculus.com/questions/46761/
Latest estimate -55.3 °C"""


def _write_run(directory: Path) -> Path:
    (directory / "briefings" / "47018" / "workspace").mkdir(parents=True)
    (directory / "sessions" / "47018" / "simple").mkdir(parents=True)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "question_id": 47018,
                        "title": QUESTION,
                        "question_json": {"question_text": QUESTION},
                    }
                ]
            }
        )
    )
    (directory / "briefings" / "47018" / "briefing.md").write_text(
        "## Web Research\n\nCrowd estimate: Metaculus community median was -55.3 °C.\n\n"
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

    def test_reports_briefing_and_delivered_tool_and_researcher_leaks(self, run_dir: Path) -> None:
        report = audit_run(run_dir)

        findings = report["deterministic_findings"]
        locations = [finding["location"] for finding in findings]
        assert any("briefing" in location for location in locations)
        assert sum("messages.json" in location for location in locations) >= 3
        assert any(finding["rule"] == "url" for finding in findings)
        assert any("community median" in finding["text"].casefold() for finding in findings)
        assert all(not location.endswith("#4") for location in locations)
        assert not any("unrelated market" in finding["text"] for finding in findings)
        assert report["summary"]["questions_with_deterministic_hits"] == 1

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
    def test_workspace_is_scanned_only_by_deterministic_audit(self, tmp_path):
        run_dir = _write_run(tmp_path / "run")
        before = audit_run(run_dir)
        for directory in ("briefings/47018", "sessions/47018/simple"):
            workspace_dir = run_dir / directory / "workspace"
            workspace_dir.mkdir(exist_ok=True)
            (workspace_dir / "data.txt").write_text("1 2 3 4 5\n" * 10000 + EXA_FORECAST)
        after = audit_run(run_dir)
        assert after["llm_pass_estimate_usd"] == before["llm_pass_estimate_usd"]
        assert after["llm_pass_estimated_calls"] == before["llm_pass_estimated_calls"]
        hits = {hit["location"] for hit in after["deterministic_findings"] if hit["unit"] == "workspace_text"}
        assert len(hits) == 2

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
