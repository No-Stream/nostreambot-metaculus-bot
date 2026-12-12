"""One directory per question. Programs share files and start with fresh interpreters."""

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
    LOCAL_SOURCE_READ_CHUNK_BYTES,
    PYTHON_OUTPUT_LIMIT,
    RESEARCH_FILE_BYTES,
    RESEARCH_INPUT_BYTES,
)


@dataclass
class PythonWorkspace:
    path: Path
    sources: dict[str, str] = field(default_factory=dict)
    max_result_chars: int = PYTHON_OUTPUT_LIMIT
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    latest: dict[str, str] = field(default_factory=dict)
    dates: dict[str, str] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    preview_errors: dict[str, str] = field(default_factory=dict)
    content_types: dict[str, str] = field(default_factory=dict)
    used: int = 0
    output_count: int = 0

    def __post_init__(self) -> None:
        for name in ("work", "inputs", "outputs"):
            (self.path / name).mkdir(parents=True, exist_ok=True)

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
        if not Path(stem).suffix:
            stem += mimetypes.guess_extension(content_type.partition(";")[0]) or ".bin"
        name = f"../inputs/{len(self.sources) + 1}-{stem}"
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

    async def download(self, resp: Any, url: str, content_type: str) -> Path | None:
        """Reserve each decompressed chunk before writing. Only publish a complete transfer."""
        with NamedTemporaryFile(dir=self.path, delete=False) as stream:
            partial = Path(stream.name)
            reserved = 0
            try:
                async for chunk in resp.content.iter_chunked(LOCAL_SOURCE_READ_CHUNK_BYTES):
                    if reserved + len(chunk) > RESEARCH_FILE_BYTES or self.used + len(chunk) > RESEARCH_INPUT_BYTES:
                        self.failures[url] = "Download exceeded the file or workspace limit. No partial file saved."
                        return None
                    reserved += len(chunk)
                    self.used += len(chunk)
                    stream.write(chunk)
                stream.flush()
                self.used -= reserved
                reserved = 0
                name = self.publish(url, partial, content_type, date=resp.headers.get("Last-Modified", ""))
                return self.cwd / name
            finally:
                self.used -= reserved
                self._discard_partial(partial, url)

    def _discard_partial(self, partial: Path, url: str) -> None:
        if partial.exists():
            self.failures.setdefault(url, "Download interrupted. No partial file saved.")
            partial.unlink()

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
