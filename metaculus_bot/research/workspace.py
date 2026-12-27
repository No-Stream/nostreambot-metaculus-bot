"""One directory per question. Programs share files and a per-question interpreter."""

from __future__ import annotations

import asyncio
import mimetypes
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
from urllib.parse import urlparse

from metaculus_bot.constants import (
    DOCUMENT_TEXT_PDF_MAX_BYTES,
    LOCAL_SOURCE_READ_CHUNK_BYTES,
    PYTHON_OUTPUT_LIMIT,
    RESEARCH_FILE_BYTES,
    RESEARCH_INPUT_BYTES,
)


@dataclass(frozen=True, slots=True)
class ArchivedFile:
    """What a file saved from a Wayback capture owes its readers.

    ``lead`` opens any text shown from it. Its parses are cached under ``capture_url``, so they
    never pass for the live URL's own document.
    """

    lead: str
    capture_url: str


@dataclass
class PythonWorkspace:
    path: Path
    sources: dict[str, str] = field(default_factory=dict)
    max_result_chars: int = PYTHON_OUTPUT_LIMIT
    max_file_bytes: int | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    latest: dict[str, str] = field(default_factory=dict)
    dates: dict[str, str] = field(default_factory=dict)
    archived: dict[str, ArchivedFile] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    preview_errors: dict[str, str] = field(default_factory=dict)
    content_types: dict[str, str] = field(default_factory=dict)
    used: int = 0
    output_count: int = 0
    input_count: int = 0
    process: asyncio.subprocess.Process | None = None
    spill_path: Path | None = None

    async def aclose(self) -> None:
        process, self.process = self.process, None
        if process is not None and process.returncode is None:
            process.kill()
            if process.stdout is not None:
                await process.stdout.read()
            await process.wait()

    def __post_init__(self) -> None:
        for name in ("work", "inputs", "outputs"):
            (self.path / name).mkdir(parents=True, exist_ok=True)
        self.input_count = max(
            self.input_count,
            max(
                (int(match.group(1)) for name in self.sources if (match := re.match(r"^\.\./inputs/(\d+)-", name))),
                default=0,
            ),
        )

    @property
    def cwd(self) -> Path:
        return self.path / "work"

    def save(self, url: str, body: bytes, content_type: str = "", filename: str | None = None) -> str | None:
        if len(body) > min(RESEARCH_FILE_BYTES, RESEARCH_INPUT_BYTES - self.used):
            self.failures[url] = "File exceeds remaining download space"
            return None
        return self.publish(url, body, content_type, filename=filename)

    def publish(
        self, url: str, data: bytes | Path, content_type: str, *, date: str = "", filename: str | None = None
    ) -> str:
        stem = re.sub(r"[^\w.-]", "_", filename or Path(urlparse(url).path).name)[-72:] or "source"
        self.input_count += 1
        name = f"../inputs/{self.input_count}-{stem}"
        if not Path(name).suffix:
            name += mimetypes.guess_extension(content_type.partition(";")[0].strip().lower()) or ".bin"
        target = self.cwd / name
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            data.rename(target)
        self.used += target.stat().st_size
        self.sources[name] = url
        self.latest[url] = name
        self.dates[name] = date
        self.content_types[name] = content_type
        self.failures.pop(url, None)
        return name

    def _size_refusal(self, size: int, max_bytes: int, *, reserved: int = 0) -> str | None:
        """Why a file of ``size`` bytes cannot be kept; ``reserved`` of them are already charged."""
        if size > max_bytes:
            return f"Download exceeded the file limit of {max_bytes} bytes."
        if self.used - reserved + size > RESEARCH_INPUT_BYTES:
            return f"Download exceeded the workspace limit of {RESEARCH_INPUT_BYTES} bytes."
        return None

    async def stage(self, resp: Any, url: str, *, max_bytes: int | None = None) -> Path | None:
        """Reserve streamed bytes until the caller publishes or discards them.

        None means the file was refused and ``failures`` says why: too big, by the server's own
        declaration or by count, or still arriving when time ran out. A slow body small enough for
        the archive or the paid reader raises its timeout instead, so the ladder can still try those.
        """
        self.failures.pop(url, None)
        limits = (RESEARCH_FILE_BYTES, max_bytes, self.max_file_bytes)
        file_limit = min(limit for limit in limits if limit is not None)
        declared = int(resp.headers.get("Content-Length") or 0)
        if refusal := self._size_refusal(declared, file_limit):
            self.failures[url] = f"The file is {declared} bytes. {refusal}"
            return None
        with NamedTemporaryFile(dir=self.path, delete=False) as stream:
            partial = Path(stream.name)
            reserved = 0
            complete = False
            try:
                async for chunk in resp.content.iter_chunked(LOCAL_SOURCE_READ_CHUNK_BYTES):
                    if refusal := self._size_refusal(reserved + len(chunk), file_limit, reserved=reserved):
                        self.failures[url] = refusal
                        return None
                    reserved += len(chunk)
                    self.used += len(chunk)
                    stream.write(chunk)
                stream.flush()
                complete = True
                return partial
            except TimeoutError:
                if reserved <= DOCUMENT_TEXT_PDF_MAX_BYTES:
                    raise
                self.failures[url] = f"Download ran out of time after {reserved} bytes. No file saved."
                return None
            finally:
                if not complete:
                    self.failures.setdefault(url, "Download interrupted. No partial file saved.")
                    self.discard(partial, reserved)

    def discard(self, path: Path, reserved: int | None = None) -> None:
        self.used -= path.stat().st_size if reserved is None else reserved
        path.unlink()

    def rewrite(self, path: Path, text: str) -> None:
        tracked = any((self.cwd / name).resolve() == path.resolve() for name in self.sources)
        before = path.stat().st_size
        path.write_text(text)
        if tracked:
            self.used += path.stat().st_size - before

    def remove(self, name: str) -> None:
        self.discard(self.cwd / name)
        url = self.sources.pop(name)
        if self.latest.get(url) == name:
            del self.latest[url]
        self.dates.pop(name, None)
        self.archived.pop(name, None)
        self.content_types.pop(name, None)
        self.preview_errors.pop(name, None)

    def publish_staged(self, url: str, path: Path, content_type: str, *, date: str = "") -> str:
        self.used -= path.stat().st_size
        return self.publish(url, path, content_type, date=date)

    async def download(self, resp: Any, url: str, content_type: str) -> Path | None:
        path = await self.stage(resp, url)
        if path is None:
            return None
        name = self.publish_staged(url, path, content_type, date=resp.headers.get("Last-Modified", ""))
        return self.cwd / name

    def inventory(self) -> str:
        if not self.sources:
            return ""
        return "\n\nFiles ready for Python (read-only)\n" + "\n".join(
            f"{name} ({(self.cwd / name).stat().st_size} bytes) {url} {self.dates[name]}".rstrip()
            for name, url in self.sources.items()
        )


workspace: ContextVar[PythonWorkspace] = ContextVar("python_workspace")


def new_workspace() -> tuple[TemporaryDirectory[str], PythonWorkspace]:
    directory = TemporaryDirectory(prefix="research-")
    return directory, PythonWorkspace(Path(directory.name))
