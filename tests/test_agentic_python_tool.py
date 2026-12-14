import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from metaculus_bot.research.agentic import python_tool, tools
from metaculus_bot.research.agentic.python_tool import run_python
from metaculus_bot.research.workspace import PythonWorkspace, workspace


@pytest_asyncio.fixture
async def ws(tmp_path):
    session = PythonWorkspace(tmp_path / "q")
    try:
        yield session
    finally:
        await session.aclose()


@pytest.mark.asyncio
class TestPythonTool:
    async def test_permissions(self, tmp_path: Path, monkeypatch, ws):
        monkeypatch.setenv("SENTINEL_KEY", "secret-value")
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

    async def test_timeout_failure_recovery_and_persistent_interpreter(self, ws):
        timeout = await run_python("import time;time.sleep(5)", ws, timeout_s=0.1)
        assert timeout.status == "error"
        result = await run_python("value=2;open('data','w').write('5');raise ValueError('bad-data')", ws)
        assert result.status == "error"
        assert "bad-data" in result.content_markdown
        result = await run_python("assert value == 2;print(value+int(open('data').read()))", ws)
        assert int(result.content_markdown) == 7
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(run_python("import time;time.sleep(5)", ws), timeout=0.15)
        assert not ws.lock.locked()

    async def test_namespaces_are_isolated_and_closed(self, tmp_path):
        first = PythonWorkspace(tmp_path / "first")
        second = PythonWorkspace(tmp_path / "second")
        assert (await run_python("value = 42", first)).status == "ok"
        assert (await run_python("assert 'value' not in globals()", second)).status == "ok"
        assert (await run_python("assert value == 42", first)).status == "ok"
        process = first.process
        assert process is not None
        await first.aclose()
        assert process.returncode is not None
        await second.aclose()

    async def test_stdin_and_background_threads_between_calls(self, ws):
        code = """
import sys, threading
assert sys.stdin.read() == ''
counter = [0]
def count():
    while True:
        counter[0] += 1
threading.Thread(target=count, daemon=True).start()
while not counter[0]:
    pass
"""
        assert (await run_python(code, ws)).status == "ok"
        process = ws.process
        assert process is not None
        assert Path(f"/proc/{process.pid}/status").read_text().split("State:", 1)[1].lstrip().startswith("T")
        assert (await run_python("assert counter[0] > 0", ws)).status == "ok"
        await ws.aclose()

    async def test_view_plot(self, ws):
        result = await run_python("import matplotlib.pyplot as p;p.plot([1,2]);p.savefig('plot.png')", ws)
        assert result.status == "ok", result.content_markdown
        token = workspace.set(ws)
        try:
            viewer = next(t for t in tools.build_gap_fill_tools("data") if t.name == "view_image")
            outcome = await viewer.handler(images=[{"url": "plot.png"}, {"url": "../../hidden.png"}])
            assert len(outcome.image_views) == 1
            assert outcome.image_views[0].width > 0
        finally:
            workspace.reset(token)

    async def test_outputs_count_once_and_exhaustion_is_explicit(self, ws, monkeypatch):
        monkeypatch.setattr(python_tool, "RESEARCH_WORK_BYTES", 65536)
        first = await run_python("open('x','wb').write(bytes(40000))", ws)
        assert first.status == "ok"
        second = await run_python("print('a'*10000)", ws)
        assert second.status == "ok"
        last = await run_python("print('a'*30000)", ws)
        assert last.status == "error"
        assert last.truncated
        assert (ws.cwd / "x").stat().st_size == 40000

    async def test_cancel_discards_undisclosed_output_and_preserves_saved_output(self, ws):
        ws.max_result_chars = 900
        saved = await run_python("print('a' * 1000)", ws)
        assert saved.local_file
        task = asyncio.create_task(run_python("import time; print('written', flush=True); time.sleep(30)", ws))
        abandoned = ws.path / "outputs" / "2.txt"
        for _ in range(100):
            if abandoned.exists() and abandoned.stat().st_size:
                break
            await asyncio.sleep(0.02)
        assert abandoned.stat().st_size
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not abandoned.exists()
        assert not ws.lock.locked()
        result = await run_python(f"print(len(open({saved.local_file!r}).read()))", ws)
        assert int(result.content_markdown) == 1001

    async def test_file_limit_and_exact_fit(self, ws, monkeypatch):
        monkeypatch.setattr(python_tool, "RESEARCH_WORK_BYTES", 65536)
        exact = await run_python("open('exact', 'wb').write(bytes(65536))", ws)
        assert exact.status == "ok"
        (ws.cwd / "exact").unlink()
        limited = await run_python(
            "import os, signal; signal.signal(signal.SIGXFSZ, signal.SIG_DFL); f=os.open('limited', os.O_CREAT | os.O_WRONLY, 0o600); os.write(f, bytes(65536)); os.write(f, b'x')",
            ws,
        )
        assert limited.status == "error"
        assert (ws.cwd / "limited").stat().st_size == 65536
        (ws.cwd / "limited").unlink()
        failed = await run_python("raise ValueError('failure')", ws)
        assert failed.status == "error"
        stdout = await run_python("print('x' * 70000)", ws)
        assert stdout.status == "error"
        assert stdout.local_file
        assert limited.content_markdown.splitlines()[0] == stdout.content_markdown.splitlines()[0]
        assert limited.content_markdown.splitlines()[0] != failed.content_markdown.splitlines()[0]

    @pytest.mark.parametrize("reader", ["polars", "pyarrow"])
    async def test_large_table_aggregate(self, ws, reader):
        rows = 3_145_728
        name = ws.save("https://example.org/units.csv", b"year,units,code\n" + b"2026,12345,ABCD\n" * rows, "text/csv")
        assert name
        if reader == "polars":
            code = f"import polars as pl; df = pl.read_csv({name!r}); total = df['units'].sum()"
        else:
            code = f"import pyarrow.csv as csv, pyarrow.compute as pc; df = csv.read_csv({name!r}); total = pc.sum(df['units'])"
        result = await run_python(code + "\nprint(*df.shape, total)", ws)
        assert result.status == "ok"
        assert not result.truncated
        assert list(map(int, result.content_markdown.split())) == [rows, 3, rows * 12345]
        if reader == "polars":
            follow_up = await run_python(
                "print(df.lazy().select(pl.col('units').sum()).collect(engine='streaming').item())", ws
            )
            assert follow_up.status == "ok", follow_up.content_markdown
            assert int(follow_up.content_markdown) == rows * 12345
        assert not list(ws.cwd.iterdir())

    @pytest.mark.parametrize("cancel", [False, True])
    async def test_spill_storage_counts_and_is_removed(self, ws, monkeypatch, cancel):
        monkeypatch.setattr(python_tool, "RESEARCH_WORK_BYTES", 65536)
        code = """
import os, pathlib, time
spill = pathlib.Path(os.environ['POLARS_OOC_SPILL_DIR'])
(spill / 'data').write_bytes(bytes(4096))
print('ready', flush=True)
while not pathlib.Path('continue').exists():
    time.sleep(0.01)
"""
        task = asyncio.create_task(run_python(code, ws))
        output = ws.path / "outputs" / "1.txt"
        for _ in range(100):
            if output.exists() and output.stat().st_size:
                break
            await asyncio.sleep(0.02)
        assert output.exists()
        assert output.stat().st_size
        spill_files = list(ws.cwd.glob("*/data"))
        assert len(spill_files) == 1
        assert python_tool._remaining_space(ws) == 65536 - 4096 - output.stat().st_size
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            (ws.cwd / "continue").touch()
            result = await task
            assert result.status == "ok"
        assert not spill_files[0].parent.exists()
        assert python_tool._remaining_space(ws) == 65536
