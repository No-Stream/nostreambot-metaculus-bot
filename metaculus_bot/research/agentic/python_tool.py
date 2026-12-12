"""One directory per question. Programs share files and start with fresh interpreters."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from metaculus_bot.constants import (
    PYTHON_MEMORY_BYTES,
    PYTHON_TIMEOUT_S,
    RESEARCH_WORK_BYTES,
)
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.workspace import PythonWorkspace
from metaculus_bot.research.workspace import new_workspace as new_workspace
from metaculus_bot.research.workspace import workspace as workspace


def _usage(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue  # The running program can remove its own scratch files.
    return total


def _remaining_space(ws: PythonWorkspace) -> int:
    return RESEARCH_WORK_BYTES - _usage(ws.cwd) - _usage(ws.path / "outputs")


async def run_python(code: str, ws: PythonWorkspace, *, timeout_s: float | None = None) -> ToolOutcome:
    async with ws.lock:
        return await _execute(code, ws, PYTHON_TIMEOUT_S if timeout_s is None else timeout_s)


async def _execute(code: str, ws: PythonWorkspace, timeout_s: float) -> ToolOutcome:
    space = _remaining_space(ws)
    if space <= 0:
        return ToolOutcome(
            content_markdown="Workspace full. Existing files remain available.", method="run_python", status="error"
        )
    ws.output_count += 1
    name = f"../outputs/{ws.output_count}.txt"
    path = ws.cwd / name
    environment = {
        "LANG": "C.UTF-8",
        "HOME": str(ws.cwd),
        "TMPDIR": str(ws.cwd),
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "2",
    }
    with path.open("wb") as output:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-u",
            str(Path(__file__).with_name("python_runner.py")),
            str(PYTHON_MEMORY_BYTES),
            str(space),
            cwd=ws.cwd,
            env=environment,
            stdin=asyncio.subprocess.PIPE,
            stdout=output,
            stderr=asyncio.subprocess.STDOUT,
        )
        error = await _supervise(process, code, timeout_s, ws)
    size = path.stat().st_size
    if size >= space or _remaining_space(ws) < 0:
        error = "Workspace limit reached. Output may be incomplete."
    limit = max(64, ws.max_result_chars - 800)
    clipped = size > limit
    with path.open("rb") as source:
        if clipped:
            half = limit // 2
            head = source.read(half)
            source.seek(-half, os.SEEK_END)
            body = head + f"\n[… {size - half * 2} bytes omitted, read {name} …]\n".encode() + source.read()
        else:
            body = source.read()
    if not error and process.returncode:
        error = f"Python exited with status {process.returncode}."
    text = body.decode(errors="replace")
    if error:
        text = error + "\n" + text
    if not clipped:
        path.unlink()
    return ToolOutcome(
        content_markdown=text,
        method="run_python",
        status="error" if error else "ok",
        truncated=clipped,
        local_file=name if clipped else None,
    )


async def _supervise(process: asyncio.subprocess.Process, code: str, timeout_s: float, ws: PythonWorkspace) -> str:
    error = ""
    communication = asyncio.create_task(process.communicate(code.encode()))
    try:
        async with asyncio.timeout(timeout_s):
            while not communication.done():
                await asyncio.wait({communication}, timeout=0.1)
                if not communication.done() and await asyncio.to_thread(_remaining_space, ws) < 0:
                    error = "Workspace limit reached. Output is incomplete."
                    break
    except TimeoutError:
        error = "Python execution timed out. Output is incomplete."
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await communication
    return error
