"""Apply the same question-specific disclosure rules at delivery and during audit."""

import json
import re
import unicodedata
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from metaculus_bot.backtest.live.search import search_result_headers
from metaculus_bot.constants import (
    RESEARCH_LEAK_ATTRIBUTION,
    RESEARCH_LEAK_HOSTS,
    RESEARCH_LEAK_INTERNAL_TOOLS,
    RESEARCH_LEAK_MIN_SHINGLES,
    RESEARCH_LEAK_SHINGLE_WORDS,
)
from metaculus_bot.research.agentic.types import SourcedText, ToolOutcome, ToolSpec
from metaculus_bot.research.image_assets import ImageView
from metaculus_bot.research.market_retrieval.ranking import STRONG_TIERS
from metaculus_bot.research.workspace import PythonWorkspace, workspace

_HOST = re.compile(r"(?<![\w-])(?:" + "|".join(map(re.escape, RESEARCH_LEAK_HOSTS)) + r")(?![\w-]|\.\w)", re.I)
_ATTRIBUTION = re.compile(RESEARCH_LEAK_ATTRIBUTION, re.I)


def _shingles(text: str) -> Iterator[tuple[str, ...]]:
    window: deque[str] = deque(maxlen=RESEARCH_LEAK_SHINGLE_WORDS)
    for word in re.finditer(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()):
        window.append(word[0])
        if len(window) == RESEARCH_LEAK_SHINGLE_WORDS:
            yield tuple(window)


def workspace_text(path: Path, content_type: str = "") -> str | None:
    mime = content_type.partition(";")[0].strip().casefold()
    if mime.startswith(("image/", "audio/", "video/")):
        return None
    raw = path.read_bytes()
    if raw.startswith((b"PK\x03\x04", b"%PDF-")) or b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def _market_groups(lines: list[str]) -> list[list[int]]:
    groups: list[list[int]] = []
    bullets = []
    for i, line in enumerate(lines):
        if line.startswith("- **"):
            bullets.append(i)
        if not line.startswith("|"):
            continue
        platform = line.split("|")[1].strip()
        if platform in ("platform", "Market") or platform.startswith("---"):
            continue
        if platform.startswith("↳"):
            groups[-1].append(i)
        else:
            groups.append([i])
    # The renderer emits one rules bullet per parent market, in table order.
    if bullets:
        for group, bullet in zip(groups, bullets, strict=True):
            group.append(bullet)
    return groups


class LeakGate:
    def __init__(self, title: str, directory: Path | None = None):
        self.shingles = set(_shingles(title))
        self.count = self.search_results = self.reads = 0
        self.calls = 0
        self.log = directory / "leak_gate.jsonl" if directory else None
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            self.log.touch()

    @staticmethod
    def url_hit(text: str) -> bool:
        while "%" in text and (decoded := unquote(text)) != text:
            text = decoded
        return bool(_HOST.search(text))

    def rule(self, text: str) -> str | None:
        if self.url_hit(text):
            return "url"
        if self.shingles and len(self.shingles.intersection(_shingles(text))) >= RESEARCH_LEAK_MIN_SHINGLES:
            return "title"
        return None

    def line_rule(self, line: str) -> str | None:
        if self.url_hit(line):
            return "url"
        if _ATTRIBUTION.search(line.replace("/metaculus-bot/", "/")):
            return "attribution"
        return None

    def drop(self, rule: str, location: str, text: str) -> None:
        self.count += 1
        if self.log:
            with self.log.open("a") as log:
                log.write(json.dumps({"rule": rule, "location": location, "text": text}, ensure_ascii=False) + "\n")

    def lines(self, text: str, location: str, protected: set[str] | None = None) -> str:
        kept = []
        for line in text.splitlines(keepends=True):
            if (not protected or line.strip() not in protected) and (rule := self.line_rule(line)):
                self.drop(rule, location, line.rstrip("\r\n"))
            else:
                kept.append(line)
        return "".join(kept)

    def wrap(self, tool: ToolSpec) -> ToolSpec:
        if tool.name in RESEARCH_LEAK_INTERNAL_TOOLS:
            return tool

        async def handler(**arguments: Any) -> ToolOutcome:
            self.calls += 1
            location = f"{tool.name}:call={self.calls}"
            source_url = arguments.get("url")
            if tool.name in {"fetch", "read_document"} and isinstance(source_url, str):
                rule = self.rule(source_url)
                if rule:
                    self.reads += 1
                    self.drop(rule, location, source_url)
                    return self._blocked()

            if tool.name == "view_image" and "images" in arguments:
                allowed = []
                for image in arguments["images"]:
                    if self.url_hit(image["url"]):
                        self.drop("url", location, image["url"])
                    else:
                        allowed.append(image)
                if not allowed:
                    return self._blocked()
                arguments["images"] = allowed

            outcome = await tool.handler(**arguments)
            return self._filter(tool.name, outcome, location)

        return replace(tool, handler=handler)

    @staticmethod
    def _blocked() -> ToolOutcome:
        return ToolOutcome(content_markdown="this site is unavailable in this run", method="blocked", status="blocked")

    def _filter(self, name: str, outcome: ToolOutcome, location: str) -> ToolOutcome:
        if outcome.status == "blocked":
            return outcome
        blocked: dict[str, str] = {}
        if name in {"search_web", "search_news"}:
            content = self._search(outcome, location, blocked)
        elif name == "market_snapshot" or (
            outcome.method == "known_api" and re.search(r"(?m)^\| *platform *\|", outcome.content_markdown)
        ):
            outcome = self._market_outcome(outcome, location, blocked)
            if not self._screen_page_and_file(outcome, location, page=False):
                return self._blocked()
            content = outcome.content_markdown
        else:
            page = name in {"fetch", "read_document"}
            if not self._screen_page_and_file(outcome, location, page=page):
                self.reads += int(page)
                return self._blocked()
            content = self.lines(outcome.content_markdown, location)

        sources = self._sources(outcome.sourced_texts, location, blocked)
        links = []
        for url in outcome.links:
            if rule := blocked.get(url) or self.rule(url):
                self.drop(rule, f"{location}:link", url)
            else:
                links.append(url)
        images = self.images(outcome.image_views, location, blocked)
        return outcome.model_copy(
            update={"content_markdown": content, "sourced_texts": sources, "links": links, "image_views": images}
        )

    def _market_outcome(self, outcome: ToolOutcome, location: str, blocked: dict[str, str]) -> ToolOutcome:
        content, _ = self.market_rows(outcome.content_markdown, location, blocked, drop_same_quantity=True)
        content = self.lines(content, location)
        ws = workspace.get(None)
        if ws and outcome.local_file:
            path = (ws.cwd / outcome.local_file).resolve()
            if path.is_relative_to(ws.path.resolve()) and path.is_file():
                before = path.stat().st_size
                path.write_text(content)
                ws.used += path.stat().st_size - before
        # The known-API adapter attributes the full snapshot to its first market.
        if len(outcome.sourced_texts) == 1 and outcome.sourced_texts[0].text == outcome.content_markdown:
            retained = [url for url in outcome.links if url not in blocked]
            sources = [SourcedText(source_url=retained[0], text=content)] if retained else []
            outcome = outcome.model_copy(update={"sourced_texts": sources})
        return outcome.model_copy(update={"content_markdown": content})

    def market_rows(
        self,
        section: str,
        location: str,
        blocked: dict[str, str],
        unprotected: Callable[[str], str] = str,
        *,
        drop_same_quantity: bool = False,
    ) -> tuple[str, list[str]]:
        lines = section.split("\n")
        header = next((line.strip().strip("|").split("|") for line in lines if line.startswith("|")), [])
        relation_index = next((index for index, cell in enumerate(header) if cell.strip() == "relation"), None)
        removed = set()
        dropped = []
        for group in _market_groups(lines):
            rule = None
            if drop_same_quantity and relation_index is not None:
                cells = lines[group[0]].strip().strip("|").split("|")
                if len(cells) > relation_index and cells[relation_index].strip().casefold() in STRONG_TIERS:
                    rule = "same_quantity_market"
            if rule is None:
                for i in group:
                    text = unprotected(lines[i])
                    if rule := self.rule(text) or self.line_rule(text):
                        break
            if rule:
                market = "\n".join(lines[j] for j in group)
                self.drop(rule, location, market)
                dropped.append(market)
                removed.update(group)
                for url in re.findall(r"<(https?://[^>]+)>", lines[group[-1]]):
                    blocked[url] = rule
        return "\n".join(line for i, line in enumerate(lines) if i not in removed), dropped

    def _sources(self, items: list[SourcedText], location: str, blocked: dict[str, str]) -> list[SourcedText]:
        sources = []
        for source in items:
            if source.source_url in blocked:
                continue
            if rule := self.rule(source.source_url + "\n" + source.text):
                self.drop(rule, f"{location}:source", source.text)
                blocked[source.source_url] = rule
                continue
            text = self.lines(source.text, f"{location}:source")
            if text.strip():
                sources.append(source.model_copy(update={"text": text}))
        return sources

    def images(self, items: list[ImageView], location: str, blocked: dict[str, str] | None = None) -> list[ImageView]:
        blocked = blocked or {}
        images = []
        for image in items:
            for url in (image.source_url, image.final_url, *image.parent_page_urls):
                if rule := blocked.get(url) or ("url" if self.url_hit(url) else None):
                    self.drop(rule, f"{location}:image", url)
                    break
            else:
                images.append(image)
        return images

    def _screen_page_and_file(self, outcome: ToolOutcome, location: str, *, page: bool) -> bool:
        refused = False
        if page:
            fields = [outcome.content_markdown, *outcome.links]
            fields.extend(f"{item.source_url}\n{item.text}" for item in outcome.sourced_texts)
            for text in fields:
                if rule := self.rule(text):
                    self.drop(rule, location, text)
                    refused = True
                    break
        ws = workspace.get(None)
        name = outcome.local_file
        if ws and name:
            path = (ws.cwd / name).resolve()
            if path.is_relative_to(ws.path.resolve()) and path.is_file():
                return self.screen_file(ws, path, name, f"{location}:workspace:{name}", refused=refused, archive=True)
        return not refused

    def screen_file(
        self,
        ws: PythonWorkspace,
        path: Path,
        name: str | None,
        location: str,
        *,
        refused: bool = False,
        archive: bool = False,
    ) -> bool:
        tracked = name is not None and name in ws.sources
        if not refused:
            url = ws.sources[name] if name and tracked else ""
            text = workspace_text(path, ws.content_types.get(name, "") if name else "")
            if rule := self.rule(url) or self.rule(text or ""):
                self.drop(rule, location, f"{url}\n{text or ''}")
            else:
                if text:
                    self._filter_file_text(ws, path, text, location, tracked=tracked, archive=archive)
                return True
        if name and tracked:
            ws.discard(path)
            url = ws.sources.pop(name)
            if ws.latest.get(url) == name:
                del ws.latest[url]
            ws.dates.pop(name, None)
            ws.content_types.pop(name, None)
            ws.preview_errors.pop(name, None)
        else:
            path.unlink()
        return False

    def _filter_file_text(
        self, ws: PythonWorkspace, path: Path, text: str, location: str, *, tracked: bool, archive: bool
    ) -> None:
        filtered = self.lines(text, location)
        if filtered != text:
            before = path.stat().st_size
            path.write_text(filtered)
            if tracked:
                ws.used += path.stat().st_size - before
        if archive and self.log:
            directory = self.log.parent / "workspace"
            directory.mkdir(exist_ok=True)
            (directory / f"{location.split(':workspace:')[0]}-{path.name}.txt").write_text(filtered)

    def _search(self, outcome: ToolOutcome, location: str, blocked: dict[str, str]) -> str:
        body = outcome.content_markdown
        headers = list(search_result_headers(body))
        kept = [self.lines(body[: headers[0].start()] if headers else body, location)]
        for index, header in enumerate(headers):
            end = headers[index + 1].start() if index + 1 < len(headers) else len(body)
            section = body[header.start() : end]
            item = f"{location}:result={index + 1}"
            if rule := self.rule(section):
                self.drop(rule, item, section.rstrip())
                if header[1]:
                    blocked[header[1]] = rule
                self.search_results += int(rule == "url")
            else:
                kept.append(self.lines(section, item))
        return "".join(kept).removesuffix("\n\n")


def confirmed_leaks(run_dir: Path, ids: set[int]) -> set[int]:
    confirmed_path = run_dir / "confirmed_leaks.json"
    confirmed = json.loads(confirmed_path.read_text(encoding="utf-8")) if confirmed_path.exists() else []
    if not isinstance(confirmed, list) or any(type(qid) is not int for qid in confirmed):
        raise ValueError("confirmed_leaks.json must contain a JSON list of question IDs")
    unknown_confirmed = set(confirmed) - ids
    if unknown_confirmed:
        raise ValueError(f"confirmed leak question IDs are absent from {run_dir}: {sorted(unknown_confirmed)}")
    return set(confirmed)
