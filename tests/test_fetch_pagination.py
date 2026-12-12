import re

import pytest

from metaculus_bot.research.agentic.dispatch import format_tool_content
from metaculus_bot.research.agentic.tools import _render_fetch_outcome, _slice_fetch_window
from metaculus_bot.research.workspace import PythonWorkspace, workspace


@pytest.mark.timeout(3, method="signal")
class TestFetchPagination:
    @pytest.mark.parametrize(("length", "start"), [(20000, 2068), (20000, 2069), (20000, 2070), (120000, 92072)])
    def test_digit_boundary(self, length, start):
        text = "0123456789" * (length // 10)
        window, truncated, body = _slice_fetch_window(text, start)
        assert truncated
        assert 0 < len(body) < len(window) <= 8000
        assert body == text[start : start + len(body)]
        assert int(window.split("start_char=")[-1].split("]")[0]) == start + len(body)

    @pytest.mark.parametrize("start", [2619, 0, 20000, 20001])
    def test_dispatched_pages_reassemble(self, start):
        text = "αβγδε" * 4000
        position = start
        while True:
            outcome = _render_fetch_outcome("https://example.org", text, [], method="plain", start_char=position)
            dispatched = format_tool_content("fetch", outcome, 8000)
            assert len(dispatched) <= 8000
            body = dispatched.partition("\n\n")[2]
            if not outcome.truncated:
                assert body == text[position:]
                break
            marker = re.search(r"start_char=(\d+)", body)
            assert marker
            following = int(marker[1])
            assert position < following <= len(text)
            assert body.splitlines()[0] == text[position:following]
            position = following

    def test_exhausted_space_does_not_repeat_offset(self, tmp_path):
        ws = PythonWorkspace(tmp_path)
        ws.max_result_chars = 600
        token = workspace.set(ws)
        try:
            outcome = _render_fetch_outcome("https://example.org", "x" * 2000, [], method="plain", start_char=0)
            assert outcome.status == "error"
            assert not outcome.truncated
            assert len(format_tool_content("fetch", outcome, ws.max_result_chars)) <= ws.max_result_chars
        finally:
            workspace.reset(token)

    def test_marker_survives_full_metadata_for_original_revision(self, tmp_path):
        ws = PythonWorkspace(tmp_path)
        url = "https://example.org/download"
        original = ws.save(url, b"data", filename="x" * 70 + ".csv")
        ws.save(url, b"changed", filename="b")
        token = workspace.set(ws)
        try:
            page = _render_fetch_outcome(
                url,
                "x" * (2 * ws.max_result_chars),
                ["https://example.org/file"],
                method="plain",
                start_char=0,
                local_file=original,
                image_leads="https://example.org/plot",
            )
            assert page.local_file == original
            rendered = format_tool_content("fetch", page, ws.max_result_chars)
            assert rendered.partition("\n\n")[2] == page.content_markdown
            assert re.search(r"start_char=(\d+)", rendered)
        finally:
            workspace.reset(token)
