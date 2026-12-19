"""Exclude the platform's own forecasts from both live research arms."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from metaculus_bot.constants import METACULUS_HOST
from metaculus_bot.research.agentic.types import ToolOutcome, ToolSpec


def search_result_headers(body: str) -> Iterator[re.Match[str]]:
    # Exa titles can span lines and highlights can contain their own Markdown headings.
    return re.finditer(
        r"(?:\A|(?<=\n\n))### .*(?:\n(?!URL: |Published: |Highlights:).+)*\n"
        r"(?:URL: (.+)|(?=Published: |Highlights:))",
        body,
    )


def _metaculus_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").rstrip(".")
    return host == METACULUS_HOST or host.endswith(f".{METACULUS_HOST}")


@dataclass
class MetaculusExclusions:
    search_results: int = 0
    reads: int = 0

    def wrap(self, tool: ToolSpec) -> ToolSpec:
        if tool.name not in ("search_web", "fetch", "read_document"):
            return tool

        async def handler(**arguments: Any) -> ToolOutcome:
            if tool.name == "search_web":
                return self.filter_search(await tool.handler(**arguments))
            if _metaculus_url(arguments["url"]):
                self.reads += 1
                return ToolOutcome(
                    content_markdown="this site is unavailable in this run", method="blocked", status="blocked"
                )
            return await tool.handler(**arguments)

        return replace(tool, handler=handler)

    def filter_search(self, outcome: ToolOutcome) -> ToolOutcome:
        body = outcome.content_markdown
        headers = list(search_result_headers(body))
        retained = []
        cursor = 0
        for index, header in enumerate(headers):
            if header[1] and _metaculus_url(header[1]):
                retained.append(body[cursor : header.start()])
                cursor = headers[index + 1].start() if index + 1 < len(headers) else len(body)
                self.search_results += 1
        retained.append(body[cursor:])
        return outcome.model_copy(
            update={
                "content_markdown": "".join(retained).removesuffix("\n\n") if cursor else body,
                "sourced_texts": [item for item in outcome.sourced_texts if not _metaculus_url(item.source_url)],
                "links": [url for url in outcome.links if not _metaculus_url(url)],
            }
        )
