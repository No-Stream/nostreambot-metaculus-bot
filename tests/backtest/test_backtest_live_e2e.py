import asyncio
import json
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import pytest
from forecasting_tools.data_models.questions import QuestionState
from litellm import Usage
from litellm.utils import async_pre_call_deployment_hook

from metaculus_bot.backtest.cli import main
from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live import leak_audit
from metaculus_bot.backtest.live.manifest import build_prospective_manifest
from metaculus_bot.backtest.live.resolutions import refresh_resolutions, score_stored_forecasts
from metaculus_bot.backtest.live.runner import LiveDeps, LiveOptions, run_live
from metaculus_bot.backtest.live.trace import QuestionSpendCap
from metaculus_bot.backtest.manifest import write_manifest
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.reply_scoring import STATUS_BRIEFING_DONE, STATUS_FORECAST_EXTRACTED, STATUS_SESSION_FAILED
from metaculus_bot.backtest.run_dir import load_rows, read_run_meta
from metaculus_bot.credit_telemetry import record_llm_call_spend, spend_owner
from metaculus_bot.fallback_openrouter import record_donated_key_fallback
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.workspace import workspace
from tests.agentic_fakes import FakeLlm, response, tool_call, tool_spec
from tests.backtest.backtest_fakes import _question, first_reply
from tests.backtest.test_research_rigor_protocol import SUPPLY_REPORT, batch, conclude, fetch, plan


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
        response("Supply rose."),
        response(reply),
    ]


class TestLiveBench:
    @pytest.fixture
    def bench(self, tmp_path: Path, monkeypatch):
        types = {101: "binary", 102: "multiple_choice", 103: "numeric"}
        now = datetime.now(UTC)

        def question(post, qid):
            q = _question(qid, post, types[qid], str(qid))
            q.resolution_string = None
            q.state = QuestionState.CLOSED
            q.close_time = now + timedelta(days=1)
            return q

        monkeypatch.setattr(
            "metaculus_bot.backtest.live.runner.refresh_resolutions",
            lambda directory: refresh_resolutions(directory, fetch=question),
        )
        history = tmp_path / "by_qid"
        history.mkdir()
        latest = tmp_path / "latest"
        latest.mkdir()
        for qid in types:
            record = {
                "post_id": qid + 100,
                "timestamp": now.isoformat(),
                "run_mode": "tournament",
                "research_text": "### News Articles (AskNews)\nRetained evidence",
            }
            (history / f"{qid}.jsonl").write_text(json.dumps(record))
            (latest / f"{qid}.json").write_text(json.dumps(dict(record, source="artifact")))
        write_manifest(
            build_prospective_manifest(list(types), archive_dir=history, fetch=question, now=now),
            tmp_path / "manifest.json",
        )
        calls = Counter()

        async def page(url):
            assert not run_cache.source_read_for(url)
            record_llm_call_spend("digest", "personal", cost_usd=0.1, byok_upstream_usd=None)
            return ToolOutcome(content_markdown=SUPPLY_REPORT, method="plain")

        async def python(code):
            ws = workspace.get()
            assert not ws.sources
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
            responses = _script(types[int(qid)], arm)
            for reply in responses:
                cast(Any, reply).usage = Usage(
                    prompt_tokens=100, completion_tokens=10, total_tokens=110, cost=0.01 / len(responses)
                )
            return FakeLlm(responses)

        return (
            LiveOptions(RESEARCH_PROTOCOL, None, "high", 1000, 2, max_usd_per_question=1),
            LiveDeps(tools, llm, Mock(), time.monotonic),
            calls,
        )

    def review_all(self, tmp_path):
        assert main(["live-redact", "--run-dir", str(tmp_path)]) == 0
        for qid in (101, 102, 103):
            path = tmp_path / "briefings" / str(qid) / "redaction_review.json"
            review = json.loads(path.read_text())
            review.update(status="reviewed", reviewer="tester", notes="", remove_lines=[])
            path.write_text(json.dumps(review))

    def test_archive_review_before_sessions(self, bench, tmp_path, monkeypatch):
        _, deps, calls = bench
        directory = tmp_path / "briefings" / "101"
        for qid in (101, 102):
            path = tmp_path / "latest" / f"{qid}.json"
            record = json.loads(path.read_text())
            record.update(
                qid=qid,
                providers_used=["asknews"],
                provider_results=[],
                research_text="### News Articles (AskNews)\nRetained evidence\nCommunity forecast 55%\nRemove manually\nRepeated\nRepeated\n### Web Research (Native Search)\nhttps://www.metaculus.com/questions/1/",
            )
            path.write_text(json.dumps(record))
        flags = ["--run-dir", str(tmp_path), "--questions", "101", "102"]
        assert main(["live-redact", *flags]) == 0
        drops = [json.loads(line) for line in (directory / "leak_gate.jsonl").read_text().splitlines()]
        assert drops[0]["text"] == "Community forecast 55%"
        hits = json.loads((directory / "briefing.json").read_text())["provider_source_hits"]
        assert hits == [
            {"provider": "native_search", "rule": "url", "source": "https://www.metaculus.com/questions/1/"}
        ]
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
            "--max-usd-per-question",
            "1",
            "--i-accept-spend",
            "--model",
            "sonnet",
        ]
        reviewed = {
            **json.loads(review.read_text()),
            "status": "reviewed",
            "reviewer": "tester",
            "notes": "",
            "remove_lines": ["Remove manually"],
        }
        review.rename(directory / "pending.json")
        review.write_text(json.dumps(reviewed))
        with pytest.raises(ValueError, match="102"):
            main(run)
        other_review = directory.parent / "102" / review.name
        other_review.write_text(
            json.dumps(
                {
                    **json.loads(other_review.read_text()),
                    "status": "reviewed",
                    "reviewer": "tester",
                    "notes": "",
                    "remove_lines": ["Remove manually"],
                }
            )
        )
        review.write_text(json.dumps(dict(reviewed, remove_lines=["absent"])))
        with pytest.raises(ValueError, match="101"):
            main(run)
        assert not calls
        review.write_text(json.dumps(reviewed))
        briefing = directory / "briefing.md"
        original_briefing = briefing.read_text()
        briefing.write_text(original_briefing + "edited")
        with pytest.raises(ValueError, match="briefing changed"):
            main(run)
        assert not calls
        briefing.write_text(original_briefing)
        assert main(run) == 0
        assert models == [model_by_label("sonnet").slug] * 4
        assert read_run_meta(tmp_path)["model"]["label"] == "sonnet"
        meta_path = tmp_path / "run.json"
        meta = json.loads(meta_path.read_text())
        slug = meta["model"]["slug"]
        meta["model"]["slug"] = "different-model"
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="model"):
            main(run)
        assert json.loads(meta_path.read_text())["model"]["slug"] == "different-model"
        meta["model"]["slug"] = slug
        meta_path.write_text(json.dumps(meta))
        ledger = tmp_path / "calls.jsonl"
        rows = load_rows(ledger)
        for row in rows:
            if row.arm in (*RESEARCH_PROTOCOL.arms, "briefing"):
                assert row.extra["provider_source_hit"]
                assert row.extra["provider_source_hits"] == hits
        assert [row.cost_usd for row in rows if row.arm == "briefing"] == [0, 0]
        assert sum(row.status == STATUS_FORECAST_EXTRACTED and row.arm in RESEARCH_PROTOCOL.arms for row in rows) == 4
        assert calls.total() == 4
        ledger.write_text(
            "".join(
                line
                for line in ledger.read_text().splitlines(True)
                if not (json.loads(line)["question_id"] == 101 and json.loads(line)["arm"].startswith("rigor"))
            )
        )
        review.write_text(json.dumps(dict(reviewed, remove_lines=["Repeated"])))
        with pytest.raises(ValueError, match="101"):
            main(run)
        assert calls.total() == 4
        review.write_text(json.dumps(reviewed))
        original = directory / "review_input.md"
        original_text = original.read_text()
        original.unlink()
        with pytest.raises(ValueError, match="Missing original"):
            main(run)
        original.write_text(original_text)
        delivered = directory / "briefing.md"
        delivered_text = delivered.read_text()
        delivered.write_text(delivered_text + "edited")
        with pytest.raises(ValueError, match="briefing changed"):
            main(run)
        delivered.write_text(delivered_text)
        for arm in RESEARCH_PROTOCOL.arms:
            messages = json.loads((tmp_path / "sessions" / "101" / arm / "messages.json").read_text())
            assert "Retained evidence" in messages[1]["content"]
            assert "Remove manually" not in messages[1]["content"]
        assert "Remove manually" not in (directory / "briefing.md").read_text().splitlines()
        assert main(run) == 0
        assert calls.total() == 5
        assert calls["101:rigor"] == 2
        with pytest.raises(ValueError, match="model"):
            main([*run[:-1], "haiku"])

    async def test_pairs_resume_and_score(self, bench, tmp_path, capsys):
        options, deps, calls = bench
        options = replace(options, excluded_tools=("search_news",))
        self.review_all(tmp_path)
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert read_run_meta(tmp_path)["excluded_tools"] == ["search_news"]
        path = tmp_path / "calls.jsonl"
        rows = load_rows(path)
        assert len(path.read_text().splitlines()) == len(rows) == 15
        for row in rows:
            if row.arm == "briefing":
                assert row.status == STATUS_BRIEFING_DONE
                assert row.cost_usd == 0
                continue
            assert row.status == STATUS_FORECAST_EXTRACTED
            assert row.forecast is not None
            if row.arm in options.experiment.arms:
                assert row.cost_usd == pytest.approx(0.1 + 0.01)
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
                    "--question-concurrency",
                    "2",
                    "--calibrate-from",
                    str(tmp_path),
                    "--exclude-tools",
                    "search_news",
                ]
            )
            == 0
        )
        plan = json.loads(capsys.readouterr().out)
        assert plan["theoretical_upper_bound_usd_per_question"] > plan["per_question_usd"] > 0
        assert plan["minimum_budget_usd"] == 2 * plan["recommended_max_usd_per_question"] > 0
        assert plan["max_in_flight_call_usd"] > 0
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert len(calls) == 6
        assert set(calls.values()) == {1}
        with pytest.raises(ValueError, match="excluded tools"):
            await run_live(tmp_path, replace(options, excluded_tools=()), deps=deps)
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
        assert calls.total() == 7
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

    async def test_forecast_starts_after_assistant_report(self, bench, tmp_path):
        options, deps, _ = bench
        self.review_all(tmp_path)
        sessions = {}

        def capture(config):
            sessions[spend_owner.get()] = llm = deps.llm_call_for(config)
            return llm

        options = replace(options, question_ids=(101,))
        assert await run_live(tmp_path, options, deps=replace(deps, llm_call_for=capture)) == 0
        for arm in ("simple", "rigor"):
            request = sessions[f"101:{arm}"].calls[-1]["messages"]
            report, prompt = request[-2:]
            assert (report["role"], prompt["role"]) == ("assistant", "user")
            assert report["content"]
            assert not report.get("tool_calls")
            directory = tmp_path / "sessions" / "101" / arm
            assert json.loads((directory / "messages.json").read_text())[-3] == report
        assert json.loads((tmp_path / "sessions/101/rigor/summary.json").read_text())["stop_reason"] == "concluded"

    async def test_budget(self, bench, tmp_path):
        options, deps, calls = bench
        self.review_all(tmp_path)
        assert await run_live(tmp_path, replace(options, budget_usd=0.001), deps=deps) == 1
        assert not calls

    async def test_question_cap_and_resume(self, bench, tmp_path):
        options, deps, calls = bench
        self.review_all(tmp_path)
        options = replace(options, max_usd_per_question=0.05, budget_usd=1, question_concurrency=1)
        assert await run_live(tmp_path, options, deps=deps) == 0
        rows = [r for r in load_rows(tmp_path / "calls.jsonl") if r.arm in options.experiment.arms]
        assert len(rows) == 6
        assert all(r.status == STATUS_SESSION_FAILED and r.error == "question_spend_cap" for r in rows)
        assert all("continuation" not in r.extra["spend_by_role"] for r in rows)
        meta = read_run_meta(tmp_path)
        assert meta["max_usd_per_question"] == options.max_usd_per_question
        assert meta["summary"]["spent_usd"] == pytest.approx(sum(r.cost_usd or 0 for r in rows))
        assert 0.3 <= meta["summary"]["spent_usd"] <= options.budget_usd
        with pytest.raises(ValueError, match="max_usd_per_question"):
            await run_live(tmp_path, replace(options, max_usd_per_question=1), deps=deps)
        assert calls.total() == 6

    async def test_only_in_flight_completions_can_overshoot(self, bench, tmp_path):
        options, deps, _ = bench
        self.review_all(tmp_path)
        options = replace(options, budget_usd=0.1, max_usd_per_question=0.1)
        barrier = asyncio.Barrier(2)
        issued = []

        async def call(messages, tools):
            issued.append(messages)
            assert len(issued) <= 2
            await barrier.wait()
            reply = response("done")
            cast(Any, reply).usage = Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110, cost=0.12)
            return reply

        assert await run_live(tmp_path, options, deps=replace(deps, llm_call_for=lambda _: call)) == 1
        assert len(issued) == 2
        assert read_run_meta(tmp_path)["summary"]["spent_usd"] == pytest.approx(0.24)
        rows = [r for r in load_rows(tmp_path / "calls.jsonl") if r.arm in options.experiment.arms]
        assert len(rows) == 2
        assert all(r.error == "question_spend_cap" and r.cost_usd == pytest.approx(0.12) for r in rows)

    async def test_parser_charge_blocks_fallback(self, bench, tmp_path, monkeypatch):
        options, deps, _ = bench
        self.review_all(tmp_path)
        options = replace(options, question_ids=(101,), max_usd_per_question=0.3)
        attempts = []

        async def parse(*args, **kwargs):
            await async_pre_call_deployment_hook({}, "acompletion")
            attempts.append(spend_owner.get())
            record_llm_call_spend("parser", "personal", cost_usd=0.31, byok_upstream_usd=None)
            with pytest.raises(QuestionSpendCap):
                await async_pre_call_deployment_hook({}, "acompletion")
            raise ValueError("invalid parse")

        monkeypatch.setattr("metaculus_bot.backtest.live.session.extract_reply", parse)
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert len(attempts) == 1
        rows = [r for r in load_rows(tmp_path / "calls.jsonl") if r.arm in options.experiment.arms]
        assert all(r.error == "question_spend_cap" for r in rows)
        assert sum(r.extra["spend_by_role"]["parser"] for r in rows) == pytest.approx(0.31)

    async def test_reserve_per_pair(self, bench, tmp_path):
        options, deps, calls = bench
        self.review_all(tmp_path)
        options = replace(options, budget_usd=0.5, max_usd_per_question=0.25)
        assert await run_live(tmp_path, options, deps=deps) == 1
        assert calls.total() == 4
        assert read_run_meta(tmp_path)["summary"]["spent_usd"] == pytest.approx(0.44)

    async def test_failed_sessions(self, bench, tmp_path):
        options, deps, _ = bench

        self.review_all(tmp_path)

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
        self.review_all(tmp_path)
        monkeypatch.setattr("metaculus_bot.fallback_openrouter._generic_key_fallback_count", 7)
        monkeypatch.setattr("metaculus_bot.fallback_openrouter.is_suppressible_credit_error", lambda exc: False)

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

        assert await run_live(tmp_path, options, deps=replace(deps, llm_call_for=llm)) == 1
        rows = load_rows(tmp_path / "calls.jsonl")
        briefings = [row for row in rows if row.arm == "briefing"]
        assert {row.question_id: row.extra["personal_key_fallbacks"] for row in briefings} == {101: 0, 102: 0, 103: 0}
        summary = read_run_meta(tmp_path)["summary"]
        assert summary["personal_key_fallbacks"] == 1
        assert sum(row.extra.get("personal_key_fallbacks", 0) for row in rows if row.arm == "rigor") == 1
        assert summary["personal_key_fallbacks_by_question"] == {"101": 0, "102": 1, "103": 0}
        assert await run_live(tmp_path, options, deps=deps) == 0
        assert summary["spent_usd"] == pytest.approx(6 * (0.1 + 0.01))

    async def test_tool_events_use_outcomes_when_rendered_headers_are_absent(self, bench, tmp_path, monkeypatch):
        options, deps, _ = bench
        self.review_all(tmp_path)
        options = replace(options, question_ids=(101,))

        async def blocked(**arguments):
            return ToolOutcome(content_markdown="blocked by test", method="blocked", status="blocked")

        def tools(*args, **kwargs):
            return [
                replace(tool, handler=blocked) if tool.name == "run_python" else tool
                for tool in deps.build_tools(*args, **kwargs)
            ]

        def body_only(tool_name, outcome, max_chars):
            return outcome.content_markdown[:max_chars]

        monkeypatch.setattr("metaculus_bot.research.agentic.dispatch.format_tool_content", body_only)
        monkeypatch.setattr("metaculus_bot.backtest.live.rigor.protocol.format_tool_content", body_only)
        assert await run_live(tmp_path, options, deps=replace(deps, build_tools=tools)) == 0

        for arm in options.experiment.arms:
            directory = tmp_path / "sessions" / "101" / arm
            messages = json.loads((directory / "messages.json").read_text())
            event_rows = [json.loads(line) for line in (directory / "tool_events.jsonl").read_text().splitlines()]
            blocked_events = [event for event in event_rows if event["status"] == "blocked"]
            assert blocked_events
            assert leak_audit._blocked_tool_ids(directory) == {event["call_id"] for event in blocked_events}
            message_contents = {
                message["tool_call_id"]: message["content"] for message in messages if message["role"] == "tool"
            }
            assert all("status: blocked" not in message_contents[event["call_id"]] for event in blocked_events)
            if arm == "simple":
                private_forecast = next(event for event in event_rows if event["name"] == "private_forecast")
                assert private_forecast["status"] == "ok"
                assert private_forecast["method"] == "internal"

    async def test_refresh_blocks_question_resolved_since_manifest(self, bench, tmp_path, monkeypatch):
        options, deps, _ = bench

        def refresh(directory):
            def fetch(post, qid):
                question = _question(qid, post, {101: "binary", 102: "multiple_choice", 103: "numeric"}[qid], str(qid))
                question.resolution_string = "yes" if qid == 101 else None
                return question

            return refresh_resolutions(directory, fetch=fetch)

        monkeypatch.setattr("metaculus_bot.backtest.live.runner.refresh_resolutions", refresh)
        with pytest.raises(ValueError, match="resolved question"):
            await run_live(tmp_path, options, deps=deps)
