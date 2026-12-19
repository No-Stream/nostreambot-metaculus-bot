import json
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from forecasting_tools.data_models.questions import QuestionState

from metaculus_bot.backtest.cli import main
from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live.manifest import build_prospective_manifest
from metaculus_bot.backtest.live.resolutions import refresh_resolutions, score_stored_forecasts
from metaculus_bot.backtest.live.runner import LiveDeps, LiveOptions, run_live
from metaculus_bot.backtest.manifest import write_manifest
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.reply_scoring import STATUS_BRIEFING_DONE, STATUS_FORECAST_EXTRACTED, STATUS_SESSION_FAILED
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta
from metaculus_bot.credit_telemetry import record_llm_call_spend, spend_owner
from metaculus_bot.fallback_openrouter import record_donated_key_fallback
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.orchestrator import Briefing
from metaculus_bot.research.workspace import workspace
from tests.agentic_fakes import FakeLlm, response, tool_call, tool_spec
from tests.backtest.backtest_fakes import _question, first_reply
from tests.backtest.test_research_rigor_protocol import batch, conclude, fetch, plan


def _script(qtype, arm):
    reply = first_reply(qtype, "final")
    prior = json.loads(reply.splitlines()[2])
    python = batch(tool_call("python", "run_python", {"code": arm}))
    if arm == "simple":
        return [
            batch(tool_call("prior", "private_forecast", prior)),
            batch(fetch("page")),
            python,
            response("finished"),
            response(reply),
        ]

    def finding(key, claim, **kwargs):
        return batch(
            tool_call(key, "record_findings", {"findings": [{"claim": claim, "evidence_refs": ["ev_1"], **kwargs}]})
        )

    return [
        batch(fetch("early")),
        batch(plan(dry_run_forecast=prior)),
        batch(fetch("page")),
        python,
        finding("typed", "Supply rose", quote="fake"),
        finding("first", "Supply rose"),
        finding("lint", "Demand will likely rise"),
        finding("second", 'A source said "likely"'),
        batch(conclude("early_end")),
        batch(conclude("end", gap_accounting=[{"gap_id": "gap_supply", "actions_taken": "Fetched report"}])),
        response(reply),
    ]


class TestLiveBench:
    @pytest.fixture
    def bench(self, tmp_path: Path):
        types = {101: "binary", 102: "multiple_choice", 103: "numeric"}
        now = datetime.now(UTC)

        def question(post, qid):
            q = _question(qid, post, types[qid], str(qid))
            q.resolution_string = None
            q.state = QuestionState.CLOSED
            q.close_time = now - timedelta(days=1)
            return q

        for qid in types:
            (tmp_path / f"{qid}.jsonl").write_text(json.dumps({"post_id": qid + 100, "timestamp": now.isoformat()}))
        write_manifest(
            build_prospective_manifest(list(types), archive_dir=tmp_path, fetch=question, now=now),
            tmp_path / "manifest.json",
        )
        calls = Counter()
        url = "https://example.org/report"

        async def gather(q):
            calls[spend_owner.get()] += 1
            workspace.get().publish(url, b"base", "text/plain")
            run_cache.put(url, run_cache.TextRead(url, "cached", 200, "text/plain"), route="direct")
            record_llm_call_spend("provider", "personal", cost_usd=0.2, byok_upstream_usd=None)
            return Briefing("data", [], None, [url], [])

        async def page(url):
            assert not run_cache.source_read_for(url)
            record_llm_call_spend("digest", "personal", cost_usd=0.1, byok_upstream_usd=None)
            return ToolOutcome(content_markdown="Supply rose.", method="plain")

        async def python(code):
            ws = workspace.get()
            assert (ws.cwd / ws.latest[url]).read_bytes() == b"base"
            assert not (ws.cwd / "private").exists()
            (ws.cwd / "private").write_text(code)
            return ToolOutcome(content_markdown=code, method="python")

        def tools(*a, **kw):
            return [tool_spec("fetch", page), tool_spec("search_web", page), tool_spec("run_python", python)]

        def llm(config):
            owner = spend_owner.get()
            assert owner
            calls[owner] += 1
            qid, arm = owner.split(":")
            return FakeLlm(_script(types[int(qid)], arm))

        return (
            LiveOptions(RESEARCH_PROTOCOL, None, "high", 1000, 2, briefing_source="live"),
            LiveDeps(gather, tools, llm, Mock(), time.monotonic),
            calls,
        )

    def test_archive_review_before_sessions(self, bench, tmp_path, monkeypatch):
        _, deps, calls = bench
        directory = tmp_path / "briefings" / "101"
        for qid in (101, 102):
            path = tmp_path / f"{qid}.jsonl"
            record = json.loads(path.read_text())
            record.update(
                qid=qid,
                providers_used=["asknews"],
                provider_results=[],
                research_text="### News Articles (AskNews)\nRetained evidence\nCommunity forecast 55%\nRemove manually\nRepeated\nRepeated",
            )
            path.write_text(json.dumps(record))
        flags = ["--run-dir", str(tmp_path), "--questions", "101", "102"]
        assert main(["live-redact", *flags]) == 0
        assert json.loads((directory / "leak_gate.jsonl").read_text())["text"] == "Community forecast 55%"
        review = directory / "redaction_review.json"
        assert json.loads(review.read_text())["status"] == "pending"
        models = []

        def llm(config):
            models.append(config.model)
            return deps.llm_call_for(config)

        async def python(code):
            assert not workspace.get().sources
            return ToolOutcome(content_markdown=code, method="python")

        def tools(*args, **kwargs):
            return [*deps.build_tools(*args, **kwargs)[:-1], tool_spec("run_python", python)]

        monkeypatch.setattr(
            "metaculus_bot.backtest.live.runner._production", lambda: replace(deps, llm_call_for=llm, build_tools=tools)
        )
        run = [
            "live-run",
            *flags,
            "--experiment",
            "research_protocol",
            "--budget-usd",
            "10000",
            "--i-accept-spend",
            "--model",
            "sonnet",
        ]
        reviewed = {"status": "reviewed", "reviewer": "tester", "notes": "", "remove_lines": ["Remove manually"]}
        review.rename(directory / "pending.json")
        with pytest.raises(ValueError, match="archive"):
            main([*run, "--questions", "101", "--briefing-source", "live"])
        review.write_text(json.dumps(reviewed))
        with pytest.raises(ValueError, match="102"):
            main(run)
        (directory.parent / "102" / review.name).write_text(json.dumps(reviewed))
        for line in ("absent", "Repeated"):
            review.write_text(json.dumps(dict(reviewed, remove_lines=[line])))
            with pytest.raises(ValueError, match="101"):
                main(run)
        assert not calls
        review.write_text(json.dumps(reviewed))
        assert main(run) == 0
        assert models == [model_by_label("sonnet").slug] * 4
        assert read_run_meta(tmp_path)["model"]["label"] == "sonnet"
        ledger = tmp_path / "calls.jsonl"
        rows = load_rows(ledger)
        assert [row.cost_usd for row in rows if row.arm == "briefing"] == [0, 0]
        assert sum(row.status == STATUS_FORECAST_EXTRACTED and row.arm in RESEARCH_PROTOCOL.arms for row in rows) == 4
        assert calls.total() == 4
        for arm in RESEARCH_PROTOCOL.arms:
            messages = json.loads((tmp_path / "sessions" / "101" / arm / "messages.json").read_text())
            assert "Retained evidence" in messages[1]["content"]
            assert "Remove manually" not in messages[1]["content"]
        assert "Remove manually" not in (directory / "briefing.md").read_text().splitlines()
        ledger.write_text(
            "".join(
                line
                for line in ledger.read_text().splitlines(True)
                if not (json.loads(line)["question_id"] == 101 and json.loads(line)["arm"].startswith("rigor"))
            )
        )
        assert main(run) == 0
        assert calls.total() == 5
        assert calls["101:rigor"] == 2
        with pytest.raises(ValueError, match="model"):
            main([*run[:-1], "haiku"])

    async def test_pairs_resume_and_score(self, bench, tmp_path, capsys):
        options, deps, calls = bench
        assert await run_live(tmp_path, options, deps=deps) == 0
        path = tmp_path / "calls.jsonl"
        rows = load_rows(path)
        assert len(path.read_text().splitlines()) == len(rows) == 15
        for row in rows:
            if row.arm == "briefing":
                assert row.status == STATUS_BRIEFING_DONE
                assert row.cost_usd == pytest.approx(0.2)
                continue
            assert row.status == STATUS_FORECAST_EXTRACTED
            assert row.forecast is not None
            if row.arm in options.experiment.arms:
                assert row.cost_usd == pytest.approx(0.1)
                self.check_trace(tmp_path / "sessions" / str(row.question_id) / row.arm, row)
        assert main(["report", "--run-dir", str(tmp_path), "--experiment", options.experiment.name]) == 0
        assert json.loads((tmp_path / "report.json").read_text())["process"]["rigor"]["sessions"] == 3
        capsys.readouterr()
        assert (
            main(
                [
                    "live-plan",
                    "--run-dir",
                    str(tmp_path),
                    "--experiment",
                    options.experiment.name,
                    "--calibrate-from",
                    str(tmp_path),
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["per_question_usd"] == pytest.approx(0.2)
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert len(calls) == 9
        assert set(calls.values()) == {1}
        with pytest.raises(ValueError, match="effort"):
            await run_live(tmp_path, replace(options, effort="low"), deps=deps)
        path.write_text(
            "".join(
                line
                for line in path.read_text().splitlines(True)
                if not (json.loads(line)["question_id"] == 101 and json.loads(line)["arm"].startswith("rigor"))
            )
        )
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert calls.total() == 10
        assert calls["101:rigor"] == 2
        assert all(
            row.extra["resumed"]
            for row in load_rows(path)
            if row.question_id == 101 and row.arm in options.experiment.arms
        )

        def resolve(post, qid):
            q = _question(qid, post, "binary", "answer")
            q.resolution_string = {101: "yes", 102: "B", 103: None}[qid]
            return q

        refresh_resolutions(tmp_path, fetch=resolve)
        assert score_stored_forecasts(tmp_path) == 8
        assert all((row.score is None) == (row.question_id == 103 or row.arm == "briefing") for row in load_rows(path))

    def check_trace(self, path, row):
        messages = json.loads((path / "messages.json").read_text())
        assert messages[0]["role"] == "system"
        assert messages[-2]["role"] == "user"
        assert messages[-1]["content"] == row.reply_text
        assert [m["content"] for m in messages if m["role"] == "assistant"] == [
            r.choices[0].message.content for r in _script(row.qtype, row.arm)
        ]
        results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        assert list(results) == [c["id"] for m in messages for c in m.get("tool_calls", [])]
        events = [json.loads(line) for line in (path / "tool_events.jsonl").read_text().splitlines()]
        assert [event["call_id"] for event in events] == list(results)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["forecast"] == row.forecast
        assert summary["pre_forecast"] is not None
        for name in ("trace.md", "tool_events.jsonl", "llm_calls.jsonl", "peer_inputs.json"):
            assert (path / name).stat().st_size
        if row.arm == "rigor":
            assert summary["plan_rejections"] == summary["conclude_rejections"] == 1
            assert summary["findings_rejections"] == summary["findings_banked"] == 2
            assert (path / "findings.md").stat().st_size
            archive = json.loads((path / "protocol_archive.json").read_text())
            for rejection in archive["rejections"]:
                assert rejection["reason"] in results[rejection["call_id"]]

    async def test_budget(self, bench, tmp_path):
        options, deps, calls = bench
        assert await run_live(tmp_path, replace(options, budget_usd=0.001), deps=deps) == 1
        assert not calls

    async def test_failed_sessions(self, bench, tmp_path):
        options, deps, _ = bench

        async def fail(url):
            raise AssertionError("broken tool")

        def tools(*a, **kw):
            if spend_owner.get() == "101:simple":
                return [tool_spec("fetch", fail)]
            return deps.build_tools(*a, **kw)

        def llm(config):
            if spend_owner.get() == "102:simple":
                return FakeLlm([response("done"), response("")])
            return deps.llm_call_for(config)

        assert await run_live(tmp_path, options, deps=replace(deps, build_tools=tools, llm_call_for=llm)) == 0
        rows = [r for r in load_rows(tmp_path / "calls.jsonl") if r.arm in options.experiment.arms]
        failures = {r.question_id: r.error for r in rows if r.status == STATUS_SESSION_FAILED}
        assert failures[101] is not None
        assert "broken tool" in failures[101]
        assert failures[102] == "empty_continuation"
        assert sum(r.status == STATUS_FORECAST_EXTRACTED for r in rows) == 4
        assert read_run_meta(tmp_path)["summary"]["session_failed"] == 2

    async def test_personal_fallback_is_attributed_and_fails_after_all_questions(self, bench, tmp_path, monkeypatch):
        options, deps, _ = bench
        original_gather = deps.gather
        monkeypatch.setattr("metaculus_bot.fallback_openrouter._generic_key_fallback_count", 7)
        monkeypatch.setattr("metaculus_bot.fallback_openrouter.is_suppressible_credit_error", lambda exc: False)

        async def gather(question):
            if question.id_of_question == 101:
                for _ in range(4):
                    await record_donated_key_fallback("test", ValueError("failure"))
            return await original_gather(question)

        def llm(config):
            base = deps.llm_call_for(config)
            fallback_pending = spend_owner.get() == "102:rigor"

            async def call(messages, tools):
                nonlocal fallback_pending
                if fallback_pending:
                    fallback_pending = False
                    await record_donated_key_fallback("test", ValueError("failure"))
                return await base(messages, tools)

            return call

        assert await run_live(tmp_path, options, deps=replace(deps, gather=gather, llm_call_for=llm)) == 1
        rows = load_rows(tmp_path / "calls.jsonl")
        briefings = [row for row in rows if row.arm == "briefing"]
        assert {row.question_id: row.extra["personal_key_fallbacks"] for row in briefings} == {101: 4, 102: 0, 103: 0}
        summary = read_run_meta(tmp_path)["summary"]
        assert summary["personal_key_fallbacks"] == 5
        assert sum(row.extra.get("personal_key_fallbacks", 0) for row in rows if row.arm == "rigor") == 1
        assert summary["personal_key_fallbacks_by_question"] == {"101": 4, "102": 1, "103": 0}
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert summary["spent_usd"] == pytest.approx(1.2)
