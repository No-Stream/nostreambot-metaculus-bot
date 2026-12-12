import asyncio
from pathlib import Path

import pytest

from metaculus_bot.research.agentic import python_tool, tools
from metaculus_bot.research.agentic.python_tool import PythonWorkspace, run_python


@pytest.mark.asyncio
class TestPythonTool:
    async def test_permissions(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("SENTINEL_KEY", "secret-value")
        ws = PythonWorkspace(tmp_path / "q")
        source = ws.save("https://example.org/one", b"4")
        other = tmp_path / "private"
        other.write_text("secret")
        program = f"""
import os,socket
assert 'SENTINEL_KEY' not in os.environ
for operation in (lambda:open({str(other)!r}),lambda:open('/proc/self/environ'),lambda:open('{source}','w'),socket.socket,os.fork):
    try:
        operation()
    except PermissionError:
        continue
    raise AssertionError(operation)
print(open('{source}').read())
"""
        result = await run_python(program, ws)
        assert result.status == "ok", result.content_markdown
        assert int(result.content_markdown) == 4

    async def test_timeout_failure_recovery_and_fresh_interpreter(self, tmp_path):
        ws = PythonWorkspace(tmp_path)
        timeout = await run_python("import time;time.sleep(5)", ws, timeout_s=0.1)
        assert timeout.status == "error"
        result = await run_python("value=2;open('data','w').write('5');raise ValueError('bad-data')", ws)
        assert result.status == "error"
        assert "bad-data" in result.content_markdown
        result = await run_python("assert 'value' not in globals();print(2+int(open('data').read()))", ws)
        assert int(result.content_markdown) == 7
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(run_python("import time;time.sleep(5)", ws), timeout=0.15)
        assert not ws.lock.locked()

    async def test_view_plot(self, tmp_path):
        ws = PythonWorkspace(tmp_path)
        result = await run_python("import matplotlib.pyplot as p;p.plot([1,2]);p.savefig('plot.png')", ws)
        assert result.status == "ok", result.content_markdown
        token = python_tool.workspace.set(ws)
        try:
            viewer = next(t for t in tools.build_gap_fill_tools("data") if t.name == "view_image")
            outcome = await viewer.handler(images=[{"url": "plot.png"}, {"url": "../../hidden.png"}])
            assert len(outcome.image_views) == 1
            assert outcome.image_views[0].width > 0
        finally:
            python_tool.workspace.reset(token)

    async def test_outputs_count_once_and_exhaustion_is_explicit(self, tmp_path, monkeypatch):
        ws = PythonWorkspace(tmp_path)
        monkeypatch.setattr(python_tool, "RESEARCH_WORK_BYTES", 65536)
        first = await run_python("open('x','wb').write(bytes(40000))", ws)
        assert first.status == "ok"
        second = await run_python("print('a'*10000)", ws)
        assert second.status == "ok"
        last = await run_python("print('a'*30000)", ws)
        assert last.status == "error"
        assert last.truncated
        assert (ws.cwd / "x").stat().st_size == 40000
