import io
import zipfile
from unittest.mock import AsyncMock

import aiohttp
import pytest
from docx import Document
from openpyxl import Workbook
from PIL import Image

from metaculus_bot.research import derived_api, workspace
from metaculus_bot.research.agentic import tools
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.fetch_ladder import classify, guard, ladder, run_cache, rungs
from metaculus_bot.research.fetch_ladder.context import LadderContext
from metaculus_bot.research.fetch_ladder.policy import GAP_FILL_DIRECT_POLICY, RESOLUTION_SOURCE_POLICY
from metaculus_bot.research.rendered_fetch import RenderedPage
from metaculus_bot.research.resolution_fetch_result import FetchResult
from metaculus_bot.research.source_documents import local_source_kind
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
            try:
                await ws.aclose()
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

    async def test_staged_download_requires_publication(self, tmp_path):
        ws = workspace.PythonWorkspace(tmp_path)
        path = await ws.stage(FakeResponse(200, body=b"data"), "data")
        assert path is not None
        assert ws.used == 4
        assert not ws.sources
        ws.discard(path)
        assert ws.used == 0
        assert not path.exists()

    async def test_source_kind_uses_content(self, tmp_path):
        path = tmp_path / "download.zip"
        path.write_bytes(b"<html>try again</html>")
        assert local_source_kind(path, "application/zip") is None
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("data.csv", "x\n1")
        assert local_source_kind(path, " application/octet-stream ") == "archive"
        book = Workbook()
        book.save(path)
        assert local_source_kind(path, "application/octet-stream") == "workbook"

    async def test_internal_and_throttled_reads_do_not_publish(self, tmp_path, monkeypatch):
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            ctx = LadderContext(policy=GAP_FILL_DIRECT_POLICY, retain_source=False)
            result = await classify._resolution_response_outcome(
                FakeResponse(200, body=b"User-agent: *\nDisallow: /private", content_type="text/plain"),
                "https://example.org/robots.txt",
                ctx,
            )
            assert isinstance(result, FetchResult)
            assert result.status == "success"
            ctx.retain_source = True
            result = await classify._resolution_response_outcome(
                FakeResponse(
                    200,
                    body=b"<html><body>Rate limit exceeded. Please try again later.</body></html>",
                    content_type="text/html",
                ),
                "https://example.org/download.zip",
                ctx,
            )
            assert isinstance(result, FetchResult)
            assert result.status == "throttled"
            assert not ws.sources
            assert ws.used == 0
        finally:
            workspace.workspace.reset(token)

    async def test_zip_url_html_throttle_through_dispatch(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        url = "https://example.org/download.zip"
        body = b"<html><body>Rate limit exceeded. Please try again later.</body></html>"
        session = FakeSession({url: FakeResponse(200, body=body, content_type="application/zip")})
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            result = await ladder.fetch_url(url, policy=GAP_FILL_DIRECT_POLICY, ctx=LadderContext(session=session))
            assert isinstance(result, FetchResult)
            assert result.status == "throttled"
            assert not ws.sources
            assert ws.used == 0
        finally:
            workspace.workspace.reset(token)

    async def test_provider_images_are_delivered_without_workspace_input(self, tmp_path):
        image = io.BytesIO()
        Image.new("RGB", (12, 8), "red").save(image, format="PNG")
        body = image.getvalue()
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            ctx = LadderContext(policy=RESOLUTION_SOURCE_POLICY)
            result = await classify._resolution_response_outcome(
                FakeResponse(200, body=body, content_type="image/png"),
                "https://example.org/image.png",
                ctx,
            )
            assert isinstance(result, FetchResult)
            assert isinstance(ctx.artifact_for(result), run_cache.ImageRead)
            assert not ws.sources
            assert ws.used == 0
            result = await classify._resolution_response_outcome(
                FakeResponse(200, body=body, content_type="image/png"),
                "https://example.org/image.png",
                LadderContext(policy=GAP_FILL_DIRECT_POLICY),
            )
            assert isinstance(result, FetchResult)
            assert result.local_file is not None
            assert (ws.cwd / result.local_file).read_bytes() == body
        finally:
            workspace.workspace.reset(token)

    async def test_refresh_retains_only_final_source(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        url = "https://example.org/start"
        final = "https://example.org/final.csv"
        session = FakeSession(
            {
                url: FakeResponse(
                    200,
                    body=b'<html><head><meta http-equiv="refresh" content="0;url=/final.csv"></head></html>',
                    content_type="text/html",
                ),
                final: FakeResponse(200, body=b"date,value\n2026,7\n", content_type="text/csv"),
            }
        )
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            result = await ladder.fetch_url(url, policy=GAP_FILL_DIRECT_POLICY, ctx=LadderContext(session=session))
            assert isinstance(result, FetchResult)
            assert result.status == "success"
            assert isinstance(result, FetchResult)
            assert result.local_file is not None
            assert ws.latest[url] == ws.latest[final] == result.local_file
            assert len(ws.sources) == 1
            assert ws.used == len(b"date,value\n2026,7\n")
        finally:
            workspace.workspace.reset(token)

    async def test_truncated_filename_preserves_extension(self, tmp_path):
        ws = workspace.PythonWorkspace(tmp_path)
        name = ws.save(
            "https://example.org/data", b"data", "application/octet-stream", filename="a" * 80 + "." + "b" * 71
        )
        assert name
        assert (ws.cwd / name).suffix == "." + "b" * 71
        named = ws.save("https://example.org/next", b"data", " text/csv ; charset=utf-8")
        assert named
        assert (ws.cwd / named).suffix == ".csv"

    async def test_archive_entry_limit_preserves_original(self, tmp_path, monkeypatch):
        monkeypatch.setattr("metaculus_bot.research.source_documents.LOCAL_SOURCE_MAX_ENTRIES", 1)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("one.csv", "a")
            archive.writestr("two.csv", "b")
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            result = await classify._resolution_response_outcome(
                FakeResponse(200, body=stream.getvalue(), content_type="application/octet-stream"),
                "https://example.org/export",
                LadderContext(policy=GAP_FILL_DIRECT_POLICY),
            )
            assert isinstance(result, FetchResult)
            assert result.local_file
            assert (ws.cwd / result.local_file).read_bytes() == stream.getvalue()
        finally:
            workspace.workspace.reset(token)

    @pytest.mark.parametrize("limit", ["file", "workspace"])
    async def test_redirect_limit_reports_current_request_and_keeps_prior_input(self, tmp_path, monkeypatch, limit):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        ws = workspace.PythonWorkspace(tmp_path)
        old = ws.save("https://example.org/old", b"old")
        assert old
        monkeypatch.setattr(workspace, "RESEARCH_FILE_BYTES", 6 if limit == "file" else 100)
        monkeypatch.setattr(workspace, "RESEARCH_INPUT_BYTES", 100 if limit == "file" else 9)
        url, final = "https://example.org/download", "https://example.org/landing"
        response = FakeResponse(200, content_type="application/octet-stream")

        async def chunks(_size):
            yield b"four"
            yield b"more"

        monkeypatch.setattr(response.content, "iter_chunked", chunks)
        session = FakeSession({url: FakeResponse(302, headers={"Location": final}), final: response})
        handler = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}[
            "fetch"
        ]
        token = workspace.workspace.set(ws)
        try:
            result = await handler(url=url)
            assert result.status == "error"
            assert limit in result.content_markdown.lower()
            assert ("workspace" if limit == "file" else "file limit") not in result.content_markdown.lower()
            assert (ws.cwd / old).read_bytes() == b"old"
            assert ws.used == 3
            assert url not in ws.latest
            assert final not in ws.latest
            assert [p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()] == [b"old"]
        finally:
            workspace.workspace.reset(token)

    async def test_interrupted_revision_does_not_override_later_selection(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("data.csv", "year,value\n2026,7\n")
        url = "https://example.org/archive"
        revision = "https://example.org/new-revision"
        ws = workspace.PythonWorkspace(tmp_path)
        name = ws.save(url, stream.getvalue(), "application/zip")
        assert name
        response = FakeResponse(200)

        async def interrupted(_size):
            yield b"partial"
            raise aiohttp.ClientConnectionError("interrupted")

        monkeypatch.setattr(response.content, "iter_chunked", interrupted)
        session = FakeSession(
            {
                revision: FakeResponse(302, headers={"Location": url}),
                url: response,
                "https://web.archive.org/": FakeResponse(404),
            }
        )
        token = workspace.workspace.set(ws)
        try:
            handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
            failed = await handlers["fetch"](url=revision)
            assert failed.status == "error"
            assert failed.local_file not in ws.sources
            missing = await handlers["read_document"](url=url, ask="value", member="missing.csv")
            assert missing.status == "error"
            assert "missing.csv" in missing.content_markdown
            assert missing.local_file == name
            valid = await handlers["read_document"](url=url, ask="value", member="data.csv")
            assert valid.status == "ok"
            assert valid.local_file == name
            assert (ws.cwd / name).read_bytes() == stream.getvalue()
            assert ws.used == len(stream.getvalue())
        finally:
            workspace.workspace.reset(token)

    @pytest.mark.parametrize("mime", [" Application/X-Zip-Compressed ; charset=binary", "application/octet-stream"])
    @pytest.mark.parametrize("preview_cap", [64, 100000])
    async def test_extensionless_archive_inventory_only_reads_selected_member(
        self, tmp_path, monkeypatch, mime, preview_cap
    ):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        monkeypatch.setattr(classify, "RESOLUTION_SOURCE_MAX_RESPONSE_BYTES", preview_cap)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("data.csv", "year,value\n2026,7\n")
            archive.writestr("other.csv", "year,value\n2025,3\n")
        opened = []
        original_open = zipfile.ZipFile.open

        def tracked_open(archive, name, *args, **kwargs):
            opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
            return original_open(archive, name, *args, **kwargs)

        monkeypatch.setattr(zipfile.ZipFile, "open", tracked_open)
        url = "https://example.org/export"
        session = FakeSession({url: FakeResponse(200, body=stream.getvalue(), content_type=mime)})
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            inventory = await handlers["fetch"](url=url)
            assert inventory.status == "ok"
            assert inventory.local_file
            assert not opened
            selected = await handlers["read_document"](url=url, ask="value", member="data.csv")
            assert selected.status == "ok"
            assert opened == ["data.csv"]
            assert session.requested == [url]
            assert (ws.cwd / inventory.local_file).read_bytes() == stream.getvalue()
        finally:
            workspace.workspace.reset(token)

    async def test_auxiliary_robots_feed_and_archive_do_not_create_inputs(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        url = "https://example.org/page"
        robots, feed = "https://example.org/robots.txt", "https://example.org/api/data"
        ctx = LadderContext(policy=GAP_FILL_DIRECT_POLICY)
        snapshot = rungs.wayback_snapshot_url(url, now=ctx.now)
        captured = f"https://web.archive.org/web/{ctx.now.strftime('%Y%m%d%H%M%S')}id_/{url}"
        session = FakeSession(
            {
                robots: FakeResponse(200, body=b"User-agent: *\nDisallow: /private", content_type="text/plain"),
                feed: FakeResponse(200, body=b'{"value": 7}', content_type="application/json"),
                snapshot: FakeResponse(302, headers={"Location": captured}),
                captured: FakeResponse(200, body=b"Archived data value: 7", content_type="text/plain"),
            }
        )
        ctx.session = session
        direct = FetchResult(url=url, status="blocked", text="", http_status=403, content_type=None)
        monkeypatch.setattr(derived_api, "endpoint_for", lambda _: derived_api.DerivedEndpoint(feed, url))
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            assert await tools._fetch_robots_txt(robots, ctx=ctx)
            assert await rungs._fetch_robots_txt(session, robots, {}, ctx)
            shell = FetchResult(url=url, status="js_wall", text="", http_status=200, content_type="text/html")
            derived = await rungs._derived_api_rung(session, url, shell, host_sems={}, ctx=ctx)
            assert derived is not None
            assert derived.status == "success"
            archived = await rungs._wayback_snapshot_result(session, url, direct, host_sems={}, ctx=ctx)
            assert archived is not None
            assert archived.status == "success"
            assert not ws.sources
            assert not ws.latest
            assert ws.used == 0
            assert not any(p.is_file() for p in tmp_path.rglob("*"))
        finally:
            workspace.workspace.reset(token)

    async def test_failed_download_does_not_contaminate_later_success(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        monkeypatch.setattr(rungs, "render_page", AsyncMock(return_value=None))
        monkeypatch.setattr(workspace, "RESEARCH_FILE_BYTES", 10)
        url = "https://example.org/retry.csv"
        session = FakeSession(
            {
                url: [
                    FakeResponse(200, body=b"too much content", content_type="text/csv"),
                    FakeResponse(200, body=b"x\n1\n", content_type="text/csv"),
                ]
            }
        )
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            first = await handlers["fetch"](url=url)
            assert first.status == "error"
            assert first.local_file not in ws.sources
            second = await handlers["fetch"](url=url)
            assert second.status == "ok"
            assert second.local_file
            assert (ws.cwd / second.local_file).read_bytes() == b"x\n1\n"
            assert session.requested == [url, url]
        finally:
            workspace.workspace.reset(token)

    @pytest.mark.parametrize("kind", ["workbook", "word"])
    async def test_office_package_with_generic_mime_uses_document_reader(self, tmp_path, monkeypatch, kind):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        stream = io.BytesIO()
        if kind == "workbook":
            book = Workbook()
            sheet = book.active
            assert sheet is not None
            sheet.title = "Results"
            sheet.append(["year", "value"])
            sheet.append([2026, 7])
            book.save(stream)
        else:
            document = Document()
            document.add_paragraph("The reported value is seven.")
            document.save(stream)
        url = "https://example.org/download.zip"
        session = FakeSession({url: FakeResponse(200, body=stream.getvalue(), content_type="application/octet-stream")})
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            first = await handlers["fetch"](url=url)
            assert first.status == "ok"
            assert first.local_file
            assert local_source_kind(ws.cwd / first.local_file, "application/octet-stream") == kind
            read = await handlers["read_document"](
                url=url, ask="reported value", sheet="Results" if kind == "workbook" else None
            )
            assert read.status == "ok"
            assert read.local_file == first.local_file
            assert session.requested == [url]
        finally:
            workspace.workspace.reset(token)

    async def test_zip_url_renderable_shell_reopens_through_html_route(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        url = "https://example.org/report.zip"
        shell = b'<html><body><div id="root"></div><script src="/app.js"></script></body></html>'
        session = FakeSession({url: FakeResponse(200, body=shell, content_type="application/zip")})
        render = AsyncMock(
            return_value=RenderedPage(
                url=url,
                content_type="text/html",
                html="<html><body><article>Measured value is seven.</article></body></html>",
                http_status=200,
            )
        )
        monkeypatch.setattr(rungs, "render_page", render)
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("value", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            first = await handlers["fetch"](url=url)
            assert first.status == "ok"
            assert render.await_count >= 1
            assert url not in ws.latest
            assert len(ws.sources) == 1
            assert (ws.cwd / next(iter(ws.sources))).read_bytes() == shell
            second = await handlers["fetch"](url=url)
            assert second.status == "ok"
            assert second.local_file not in ws.sources
        finally:
            workspace.workspace.reset(token)

    async def test_zip_url_login_page_uses_html_on_initial_read_and_reopen(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        monkeypatch.setattr(rungs, "render_page", AsyncMock(return_value=None))
        url = "https://example.org/login.zip"
        body = b'<html><body><form><label>Sign in</label><input name="password" type="password"></form></body></html>'
        session = FakeSession({url: FakeResponse(200, body=body, content_type="application/zip")})
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            first = await handlers["fetch"](url=url)
            second = await handlers["fetch"](url=url)
            assert first.method != "local_navigation"
            assert second.method != "local_navigation"
            assert ws.latest[url]
            assert (ws.cwd / ws.latest[url]).read_bytes() == body
        finally:
            workspace.workspace.reset(token)

    async def test_damaged_archive_remains_available_after_preview_refusal(self, tmp_path, monkeypatch):
        run_cache.clear()
        monkeypatch.setattr(guard, "is_public_http_url", AsyncMock(return_value=True))
        body = b"PK\x03\x04damaged archive bytes"
        url = "https://example.org/export"
        session = FakeSession({url: FakeResponse(200, body=body, content_type="application/octet-stream")})
        handlers = {t.name: t.handler for t in tools.build_gap_fill_tools("", ctx=LadderContext(session=session))}
        ws = workspace.PythonWorkspace(tmp_path)
        token = workspace.workspace.set(ws)
        try:
            result = await handlers["fetch"](url=url)
            assert result.status == "error"
            assert result.local_file
            assert (ws.cwd / result.local_file).read_bytes() == body
            assert ws.used == len(body)
        finally:
            workspace.workspace.reset(token)
