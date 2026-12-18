from pathlib import Path
from unittest.mock import AsyncMock

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.live import briefing
from metaculus_bot.research.fetch_ladder import run_cache
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.orchestrator import Briefing
from metaculus_bot.research.provider_diagnostics import ProviderResult
from metaculus_bot.research.workspace import workspace
from tests.backtest.backtest_fakes import _question


class TestBriefing:
    async def test_snapshot_and_workspace_isolation(self, tmp_path: Path, monkeypatch):
        url = "https://example.org/file.txt"
        image = ImageView("id", url, url, "digest", 1, 1, 1, 1, None, b"pixels", (url,))
        monkeypatch.setattr(briefing, "resolution_image_views", AsyncMock(return_value=[image]))

        async def gather(question: MetaculusQuestion):
            ws = workspace.get()
            assert ws
            ws.publish(url, b"data", "text/plain", date="today")
            run_cache.put(url, run_cache.TextRead(url, "page", 200, "text/plain"), route="direct")
            assert run_cache.source_read_for(url)
            table = "| Market | Relation | Status |\n| --- | --- | --- |\n| X | same_quantity | open |\n| Y | adjacent | open |"
            return Briefing(table, [ProviderResult("prediction_market", "ok", len(table), 10)], None, [], [url])

        snapshot = await briefing.gather_and_snapshot(_question(1, 2, "binary", "Title"), tmp_path, gather=gather)
        assert not run_cache.source_read_for(url)
        loaded = briefing.load_snapshot(tmp_path)
        assert loaded == snapshot
        assert loaded.images == [image]
        assert [row["market"] for row in loaded.market_flags] == ["X"]
        first, a = briefing.arm_workspace(loaded)
        second, b = briefing.arm_workspace(loaded)
        with first, second:
            name = a.latest[url]
            (a.cwd / name).write_bytes(b"changed")
            a.sources.clear()
            assert b.sources[name] == url
            assert b.dates[name] == "today"
            assert (b.cwd / name).read_bytes() == b"data"
            assert b.used == 4
