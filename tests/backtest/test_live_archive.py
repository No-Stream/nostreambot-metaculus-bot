import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from metaculus_bot.backtest.live.archive import build_archive
from tests.backtest.backtest_fakes import _question


def archived_question(*args):
    return _question(*args).model_copy(update={"close_time": datetime(2026, 12, 1, tzinfo=UTC)})


def write_artifact(directory: Path, qid: int, record: dict) -> Path:
    latest = directory / "latest"
    latest.mkdir(exist_ok=True)
    (latest / f"{qid}.json").write_text(json.dumps(dict(record, source="artifact")))
    return directory / "by_qid"


class TestArchivedBriefing:
    @pytest.mark.parametrize("source", ["comment_backfill", "log_backfill"])
    def test_requires_artifact(self, tmp_path, source):
        record = {
            "post_id": 99,
            "run_mode": "tournament",
            "timestamp": "2026-11-30T00:00:00Z",
            "research_text": "## News Articles (AskNews)\nNews",
            "source": source,
        }
        history = tmp_path / "by_qid"
        history.mkdir()
        (history / "12.jsonl").write_text(json.dumps(record))
        (tmp_path / "latest").mkdir()
        (tmp_path / "latest/12.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="12"):
            build_archive(archived_question(12, 99, "binary", "Title"), tmp_path / "brief", history)

    def test_uses_artifact_despite_later_comment(self, tmp_path):
        record = {
            "post_id": 99,
            "run_mode": "tournament",
            "timestamp": "2026-11-29T00:00:00Z",
            "research_text": "## News Articles (AskNews)\nNews",
            "provider_results": [{"name": "asknews", "details": {"urls": ["https://metaculus.com/q"]}}],
        }
        history = write_artifact(tmp_path, 12, record)
        history.mkdir()
        comment = dict(record, timestamp="2026-11-30T00:00:00Z", provider_results=[])
        (history / "12.jsonl").write_text("\n".join(map(json.dumps, [record, comment])))
        snapshot = build_archive(archived_question(12, 99, "binary", "Title"), tmp_path / "brief", history)
        assert snapshot.gathered_date == "2026-11-29"
        assert snapshot.provider_source_hits == [
            {"provider": "asknews", "rule": "url", "source": "https://metaculus.com/q"}
        ]

    @pytest.mark.parametrize(("mode", "date"), [("test_questions", "2026-11-30"), ("tournament", "2026-12-01")])
    def test_requires_open_tournament(self, tmp_path, mode, date):
        record = {
            "run_mode": mode,
            "timestamp": date + "T00:00:00Z",
            "post_id": 99,
            "research_text": "## News Articles (AskNews)\nNews",
        }
        history = write_artifact(tmp_path, 12, record)
        with pytest.raises(ValueError, match="12"):
            build_archive(archived_question(12, 99, "binary", "Title"), tmp_path / "brief", history)

    @pytest.mark.parametrize("prefix", ["##", "###"])
    def test_filters_market_groups_and_stops_at_loop(self, tmp_path, prefix):
        text = f"""{prefix} Prediction Market Snapshot
| platform|title|prob |
|---|---|---|
| manifold|Mirror|0.62 |
| ↳|Yes|0.62 |
| manifold|Related|0.11 |
{prefix}# Resolution criteria / rules
- **manifold** <https://example.org/one>: https://metaculus.com/q
- **manifold** <https://example.org/two>: Related
{prefix} Agentic Research Findings
Generated

---

{prefix} Resolution Source Snapshot
Generated again"""
        record = {"run_mode": "tournament", "timestamp": "2026-11-30T00:00:00Z", "post_id": 99, "research_text": text}
        history = write_artifact(tmp_path, 12, record)
        snapshot = build_archive(archived_question(12, 99, "binary", "Title"), tmp_path / "brief", history)
        assert snapshot.research.splitlines()[2:] == [
            "## Prediction Market Snapshot",
            "| platform|title|prob |",
            "|---|---|---|",
            "| manifold|Related|0.11 |",
            prefix + "# Resolution criteria / rules",
            "- **manifold** <https://example.org/two>: Related",
        ]
        assert len(snapshot.market_rows_dropped) == 1

    def test_parses_provider_sections_and_snapshot_fields(self, tmp_path: Path) -> None:
        archive = tmp_path / "archive"
        archive.mkdir()
        record = {
            "run_mode": "tournament",
            "qid": 12,
            "timestamp": "2026-11-21T21:05:30.007055+00:00",
            "post_id": 99,
            "research_text": (
                "## Web Research (Native Search)\nNative evidence.\n\n---\n\n"
                "## Prediction Market Snapshot\n"
                "| Market | Relation | Status |\n| --- | --- | --- |\n| Example | same_quantity | open |\n\n---\n\n"
                "## Resolution Source Snapshot\n### https://example.org/source\n\n---\n\n"
                "## Targeted Gap-Fill (second pass)\nDrop this.\n\n---\n\n"
                "## Agentic Research Findings\nDrop this too."
            ),
            "providers_used": ["native_search"],
            "provider_results": [{"name": "resolution_source", "details": {"sources": {"x": "ok"}}}],
        }
        history = write_artifact(archive, 12, record)

        snapshot = build_archive(archived_question(12, 99, "binary", "Question title"), tmp_path / "brief", history)

        assert "Native evidence." in snapshot.research
        assert "Drop this" not in snapshot.research
        assert snapshot.market_flags == [{"market": "Example", "relation": "same_quantity", "status": "open"}]
        assert snapshot.resolution_source_urls == ["https://example.org/source"]
        assert snapshot.gathered_date == "2026-11-21"
        assert snapshot.gathered_date in snapshot.research.splitlines()[0]
        assert snapshot.spend_usd == 0
        assert not snapshot.images
        assert not snapshot.workspace_state["sources"]

    def test_supports_on_post_archive_schema(self, tmp_path: Path) -> None:
        archive = tmp_path / "archive"
        archive.mkdir()
        # Excerpts from the archived Summit temperature briefing, including a separator inside Gemini.
        source = "https://gml.noaa.gov/aftp/data/meteorology/in-situ/sum/"
        record = {
            "run_mode": "tournament",
            "qid": 47018,
            "timestamp": "2026-11-29T03:08:06.919701Z",
            "on_post": 46761,
            "research_text": (
                "### Web Research (Google Search via Gemini)\n#### Resolution Source & Latest Observed Conditions\n\n---\n\n"
                "#### Early December 2026 Weather Forecasts\n\n---\n\n"
                "### Resolution Source Snapshot\n"
                "Snapshot of the cited resolution source(s) as of 2026-11-29 — primary grading evidence.\n\n"
                f"#### {source}\n(fetched 2026-11-29)\n\n---\n\n"
                "### Targeted Gap-Fill (second pass)\n\n#### Gap 1: What are the year-by-year December minima\n\n---\n\n"
                "### Agentic Research Findings\n\n#### data availability\n\n---\n\n"
                "### Provider Diagnostics\n\n- asknews: ok | 3355 chars | 30746 ms"
            ),
        }
        history = write_artifact(archive, 47018, record)
        snapshot = build_archive(archived_question(47018, 46761, "binary", "Title"), tmp_path / "brief", history)
        assert snapshot.resolution_source_urls == [source]
        assert snapshot.gathered_date == "2026-11-29"
        assert "#### Early December 2026 Weather Forecasts" in snapshot.research.splitlines()
        assert snapshot.research.rstrip().endswith("(fetched 2026-11-29)")
        assert not snapshot.provider_results

    @pytest.mark.parametrize("prefix", ["## ", "### "])
    def test_unknown_top_level_section_raises(self, tmp_path: Path, prefix: str) -> None:
        archive = tmp_path / "archive"
        archive.mkdir()
        record = {
            "run_mode": "tournament",
            "qid": 12,
            "timestamp": "2026-11-21T21:05:30Z",
            "post_id": 99,
            "research_text": f"{prefix}News Articles (AskNews)\nNews\n\n{prefix}Unknown Provider\nUnrecognized.",
            "providers_used": [],
        }
        history = write_artifact(archive, 12, record)

        with pytest.raises(ValueError, match="Unknown Provider"):
            build_archive(archived_question(12, 99, "binary", "Question title"), tmp_path / "brief", history)
