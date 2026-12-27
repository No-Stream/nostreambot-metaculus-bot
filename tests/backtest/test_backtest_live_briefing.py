from pathlib import Path

from metaculus_bot.backtest.live.briefing import BriefingSnapshot, arm_workspace
from metaculus_bot.constants import RESEARCH_PAGE_FILE_BYTES
from tests.resolution_source_fakes import FakeResponse


class TestBriefing:
    def test_arm_workspaces_are_isolated(self, tmp_path: Path):
        url = "https://example.org/file.txt"
        workspace_dir = tmp_path / "snapshot" / "workspace"
        filename = "../inputs/1-source.txt"
        source_path = workspace_dir / "inputs" / "1-source.txt"
        source_path.parent.mkdir(parents=True)
        source_path.write_bytes(b"data")
        snapshot = BriefingSnapshot(
            question_id=1,
            research="data",
            workspace_dir=workspace_dir,
            workspace_state={
                "sources": {filename: url},
                "latest": {url: filename},
                "dates": {filename: "today"},
                "content_types": {filename: "text/plain"},
                "used": 4,
            },
            images=[],
            provider_results=[],
            market_flags=[],
            spend_usd=0,
            unpriced_calls={},
            started_utc="started",
            finished_utc="finished",
        )

        first_temp, first = arm_workspace(snapshot)
        second_temp, second = arm_workspace(snapshot)
        with first_temp, second_temp:
            filename = first.latest[url]
            (first.cwd / filename).write_bytes(b"changed")
            first.sources.clear()

            assert second.sources[filename] == url
            assert second.dates[filename] == "today"
            assert (second.cwd / filename).read_bytes() == b"data"
            assert second.used == 4

    async def test_a_file_too_big_for_the_leak_gate_to_read_is_refused(self, tmp_path: Path):
        url = "https://example.org/bulk.csv"
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()
        snapshot = BriefingSnapshot(
            question_id=1,
            research="",
            workspace_dir=workspace_dir,
            workspace_state={},
            images=[],
            provider_results=[],
            market_flags=[],
            spend_usd=0,
            unpriced_calls={},
            started_utc="started",
            finished_utc="finished",
        )
        bulk = FakeResponse(200, headers={"Content-Length": str(RESEARCH_PAGE_FILE_BYTES + 1)}, body=b"x")

        temp, workspace = arm_workspace(snapshot)
        with temp:
            assert await workspace.stage(bulk, url) is None
            assert str(RESEARCH_PAGE_FILE_BYTES) in workspace.failures[url]
