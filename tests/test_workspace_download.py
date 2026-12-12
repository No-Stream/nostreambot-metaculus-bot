import io
import zipfile
from unittest.mock import AsyncMock

import pytest
from openpyxl import Workbook

from metaculus_bot.research import workspace
from metaculus_bot.research.agentic import tools
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.fetch_ladder import guard
from tests.resolution_source_fakes import FakeResponse, FakeSession


@pytest.mark.asyncio
class TestDownload:
    @pytest.mark.parametrize("kind", ["zip", "dat", "csv", "xlsx"])
    async def test_inspect_without_second_request(self, tmp_path, monkeypatch, kind):
        body = b"station,2026-11-16,0\n" * 300000 + b"station,2026-11-23,7\n"
        if kind == "zip":
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("stations.csv", body)
                archive.writestr("summary.csv", "date,value\n2026-11-23,7\n")
            body = stream.getvalue()
        if kind == "dat":
            body = b"\x00\x82\xff\x07"
        if kind == "xlsx":
            stream = io.BytesIO()
            book = Workbook()
            book.create_sheet("Summary").append([7])
            book.save(stream)
            with zipfile.ZipFile(stream, "a") as package:
                package.writestr("xl/media/data.bin", body)
            body = stream.getvalue()
        mime = {
            "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "zip": "application/zip",
            "csv": "text/csv",
            "dat": "application/octet-stream",
        }[kind]
        url = f"https://example.org/data.{kind}"
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        session = FakeSession({url: FakeResponse(200, body=body, content_type=mime)})
        handlers = {
            t.name: t.handler
            for t in tools.build_gap_fill_tools("stations", ctx=tools.question_ladder_context(session=session))
        }
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            result = await handlers["fetch"](url=url)
            assert result.status == "ok", result
            name = result.local_file
            assert name
            assert (ws.cwd / name).read_bytes() == body
            read = await handlers["read_document"](
                url=url, ask="station reading", member="summary.csv" if kind == "zip" else None
            )
            assert read.local_file == name
            assert session.requested == [url]
            code = {
                "zip": f"import zipfile; print(zipfile.ZipFile('{name}').read('stations.csv').strip()[-1:])",
                "dat": f"print(open('{name}','rb').read()[-1])",
                "xlsx": f"import openpyxl;print(openpyxl.load_workbook('{name}',read_only=True)['Summary']['A1'].value)",
                "csv": f"print(open('{name}').read().strip()[-1])",
            }[kind]
            assert (await run_python(code, ws)).content_markdown.strip() == ("b'7'" if kind == "zip" else "7")
        finally:
            workspace.workspace.reset(token)

    async def test_exhaustion_keeps_previous_download(self, tmp_path, monkeypatch):
        ws = workspace.PythonWorkspace(tmp_path)
        name = ws.save("old", b"one")
        monkeypatch.setattr(workspace, "RESEARCH_INPUT_BYTES", 5)
        assert await ws.download(FakeResponse(200, body=b"two"), "new", "text/plain") is None
        assert name
        assert (ws.cwd / name).read_bytes() == b"one"
        assert ws.used == 3
        assert "new" in ws.failures
        assert "new" not in ws.latest

    async def test_transfer_failure_discards_only_incomplete_revision(self, tmp_path, monkeypatch):
        ws = workspace.PythonWorkspace(tmp_path)
        name = ws.save("data", b"first")

        async def interrupted(chunk_size):
            yield b"partial"
            raise ConnectionResetError

        response = FakeResponse(200, body=b"")
        monkeypatch.setattr(response.content, "iter_chunked", interrupted)
        with pytest.raises(ConnectionResetError):
            await ws.download(response, "data", "text/plain")
        assert ws.latest["data"] == name
        assert ws.used == len(b"first")
        assert "data" in ws.failures
        assert [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()] == [b"first"]
