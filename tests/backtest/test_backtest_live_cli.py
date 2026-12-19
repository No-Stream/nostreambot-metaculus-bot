import json
from datetime import UTC, datetime

import pytest

from metaculus_bot.backtest.cli import main, parse_args
from metaculus_bot.backtest.live.manifest import build_prospective_manifest
from metaculus_bot.backtest.manifest import write_manifest
from tests.backtest.backtest_fakes import _question


class TestLiveCli:
    def test_live_plan_accepts_model(self, tmp_path):
        args = parse_args(
            [
                "live-plan",
                "--run-dir",
                str(tmp_path),
                "--experiment",
                "research_protocol",
                "--model",
                "sonnet",
            ]
        )
        assert args.model == "sonnet"

    @pytest.mark.parametrize("command", ["live-plan", "live-run"])
    def test_live_commands_accept_excluded_tools(self, command, tmp_path):
        argv = [
            command,
            "--run-dir",
            str(tmp_path),
            "--experiment",
            "research_protocol",
            "--exclude-tools",
            "search_news",
            "search_web",
        ]
        if command == "live-run":
            argv.extend(["--budget-usd", "1", "--max-usd-per-question", "0.5", "--i-accept-spend"])
        args = parse_args(argv)
        assert args.exclude_tools == ["search_news", "search_web"]

    def test_live_redact_accepts_optional_questions(self, tmp_path):
        args = parse_args(["live-redact", "--run-dir", str(tmp_path), "--questions", "46524", "47018"])
        assert args.questions == [46524, 47018]

    @pytest.mark.parametrize(
        ("command", "flags"),
        [
            ("live-run", ["--budget-usd", "1", "--max-usd-per-question", "1"]),
            ("live-run", ["--budget-usd", "1", "--i-accept-spend"]),
            ("live-run", ["--budget-usd", "1", "--i-accept-spend", "--max-usd-per-question", "0"]),
            ("live-plan", ["--briefing-source", "live"]),
            ("live-run", ["--i-accept-spend", "--max-usd-per-question", "1"]),
            ("run", ["--budget-usd", "1", "--i-accept-spend"]),
            ("plan", []),
        ],
    )
    def test_refusal(self, command, flags, tmp_path):
        with pytest.raises(SystemExit) as exc:
            parse_args([command, "--run-dir", str(tmp_path), "--experiment", "research_protocol", *flags])
        assert exc.value.code == 2

    def test_plan(self, tmp_path, capsys):
        def fetch(post, qid):
            q = _question(qid, post, "binary", "Title")
            q.resolution_string = None
            return q

        now = datetime.now(UTC)
        for qid in (1, 2):
            (tmp_path / f"{qid}.jsonl").write_text(json.dumps({"post_id": qid, "timestamp": now.isoformat()}))
        write_manifest(
            build_prospective_manifest([1, 2], archive_dir=tmp_path, fetch=fetch, now=now), tmp_path / "manifest.json"
        )
        assert (
            main(
                [
                    "live-plan",
                    "--run-dir",
                    str(tmp_path),
                    "--experiment",
                    "research_protocol",
                    "--exclude-tools",
                    "search_news",
                ]
            )
            == 0
        )
        result = json.loads(capsys.readouterr().out)
        assert result["total_usd"] == 2 * result["per_question_usd"] > 0
        assert result["usd_by_arm"]["briefing"] == 0
        assert result["model"] == "haiku"
        assert result["excluded_tools"] == ["search_news"]
        assert result["unpriced_max_calls"]["asknews"] == 0
        assert not (tmp_path / "calls.jsonl").exists()
