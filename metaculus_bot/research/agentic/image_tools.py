"""Public same-agent image viewing over bytes retained by the shared fetch ladder."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import NotRequired, TypedDict

from metaculus_bot.constants import (
    GAP_FILL_IMAGE_MAX_PER_CALL,
    GAP_FILL_IMAGE_MAX_VIEWS,
    RESOLUTION_SOURCE_MAX_RESPONSE_BYTES,
)
from metaculus_bot.research.agentic.dispatch import _run_tool_handler
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.fetch_ladder import run_cache, verdict
from metaculus_bot.research.http_fetch import pdf_parse_semaphore
from metaculus_bot.research.image_assets import ImageReadError, ImageView, normalize_image
from metaculus_bot.research.image_leads import ImageLead
from metaculus_bot.research.workspace import workspace

ImageAcquire = Callable[[str], Awaitable[PlainFetchResult]]


class ImageRequest(TypedDict):
    url: str
    crop: NotRequired[list[int] | None]


async def view_images(
    images: list[ImageRequest],
    *,
    state: ImageViewState,
    acquire: ImageAcquire,
    timeout_s: float,
) -> ToolOutcome:
    """Return each requested view and its individual result in one tool outcome."""
    if timeout_s < 0:
        raise ValueError("timeout_s must be non-negative")
    if not 1 <= len(images) <= GAP_FILL_IMAGE_MAX_PER_CALL:
        return ToolOutcome(content_markdown=f"Provide 1 to {GAP_FILL_IMAGE_MAX_PER_CALL} images.", status="error")

    tasks = [
        asyncio.create_task(
            _run_tool_handler(
                lambda image=image: view_image(image["url"], image.get("crop"), state=state, acquire=acquire)
            )
        )
        for image in images
    ]
    try:
        done, pending = await asyncio.wait(tasks, timeout=timeout_s)
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)

    outcomes = [
        task.result()
        if task in done
        else ToolOutcome(
            content_markdown=f"Image view did not finish within {timeout_s:.2f} seconds.",
            method="image_local",
            status="timeout",
        )
        for task in tasks
    ]
    return ToolOutcome(
        content_markdown="\n\n".join(
            f"{image['url']} (status={outcome.status}):\n{outcome.content_markdown}"
            for image, outcome in zip(images, outcomes, strict=True)
        ),
        links=list(dict.fromkeys(link for outcome in outcomes for link in outcome.links)),
        method="image_local",
        status="ok" if any(outcome.status == "ok" for outcome in outcomes) else "error",
        image_views=[view for outcome in outcomes for view in outcome.image_views],
    )


class ImageViewState:
    """One tool closure's normalization gate and distinct-pixel budget."""

    def __init__(self, *, worker_gate: asyncio.Semaphore | None = None) -> None:
        self._worker_gate = worker_gate
        self._view_lock = asyncio.Lock()
        self._image_ids: set[str] = set()
        self._parent_pages_by_image_url: dict[str, set[str]] = {}

    async def remember_leads(self, parent_page_urls: tuple[str, ...], leads: tuple[ImageLead, ...]) -> None:
        """Retain page provenance separately from the image's own URL aliases."""
        async with self._view_lock:
            for lead in leads:
                self._parent_pages_by_image_url.setdefault(lead.url, set()).update(parent_page_urls)

    async def normalize(
        self,
        body: bytes,
        *,
        source_url: str,
        final_url: str,
        crop: tuple[int, int, int, int] | None,
    ) -> ImageView:
        """Normalize off-loop without freeing a cancelled worker's slot early."""
        worker_gate = self._worker_gate or pdf_parse_semaphore()
        async with self._view_lock:
            parent_page_urls = tuple(sorted(self._parent_pages_by_image_url.get(source_url, ())))
        await worker_gate.acquire()
        worker = asyncio.create_task(
            asyncio.to_thread(
                normalize_image,
                body,
                source_url=source_url,
                final_url=final_url,
                crop=crop,
                parent_page_urls=parent_page_urls,
            )
        )
        worker.add_done_callback(lambda finished: self._normalization_finished(finished, worker_gate))
        view = await asyncio.shield(worker)

        async with self._view_lock:
            if view.image_id not in self._image_ids and len(self._image_ids) >= GAP_FILL_IMAGE_MAX_VIEWS:
                raise ImageReadError(
                    f"this research run has already used its {GAP_FILL_IMAGE_MAX_VIEWS} distinct image views"
                )
            self._image_ids.add(view.image_id)
        return view

    @staticmethod
    def _normalization_finished(worker: asyncio.Task[ImageView], worker_gate: asyncio.Semaphore) -> None:
        worker_gate.release()
        if worker.cancelled():
            return
        worker.exception()


def _crop_tuple(crop: list[int] | tuple[int, ...] | None) -> tuple[int, int, int, int] | None:
    if crop is None:
        return None
    if len(crop) != 4:
        raise ImageReadError("crop must contain exactly four integer coordinates")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in crop):
        raise ImageReadError("crop must contain exactly four integer coordinates")
    return crop[0], crop[1], crop[2], crop[3]


async def view_image(
    url: str,
    crop: list[int] | tuple[int, ...] | None = None,
    *,
    state: ImageViewState,
    acquire: ImageAcquire,
) -> ToolOutcome:
    """Fetch through the shared ladder, normalize retained raster bytes, and return one view."""
    ws = workspace.get(None)
    if ws is not None and "://" not in url:
        async with ws.lock:
            path = (ws.cwd / url).resolve()
            workspace_path = ws.path.resolve()
            if (
                not path.is_relative_to(workspace_path)
                or not path.is_file()
                or path.stat().st_size > RESOLUTION_SOURCE_MAX_RESPONSE_BYTES
            ):
                return ToolOutcome(
                    content_markdown="Choose an existing image in the question directory.", status="error"
                )
            source = run_cache.ImageSource(url=url, body=path.read_bytes(), content_type=None)
        return await view_image_bytes(url, source, crop, state)
    if ws is not None and url in ws.latest:
        return await view_saved_image(url, ws.latest[url], state=state, crop=crop)
    plain = await acquire(url)
    if plain.status != "ok":
        return ToolOutcome(content_markdown=plain.text, method=plain.method, status=plain.status)
    return await view_acquired_image(url, plain, crop, state=state)


async def view_saved_image(
    url: str,
    name: str,
    *,
    state: ImageViewState,
    crop: list[int] | tuple[int, ...] | None = None,
) -> ToolOutcome:
    """Read a retained raster source from the question workspace after cache eviction."""
    ws = workspace.get()
    path = (ws.cwd / name).resolve()
    if (
        name not in ws.sources
        or not path.is_relative_to(ws.path.resolve())
        or path.stat().st_size > RESOLUTION_SOURCE_MAX_RESPONSE_BYTES
    ):
        return ToolOutcome(content_markdown="Choose a saved image in the question directory.", status="error")
    body = await asyncio.to_thread(path.read_bytes)
    if not verdict._is_raster_body(body):
        return ToolOutcome(content_markdown="Saved file does not contain a supported raster image.", status="error")
    source = run_cache.ImageSource(url=ws.sources[name], body=body, content_type=ws.content_types[name])
    return await view_image_bytes(url, source, crop, state)


async def view_acquired_image(
    url: str,
    plain: PlainFetchResult,
    crop: list[int] | tuple[int, ...] | None = None,
    *,
    state: ImageViewState,
) -> ToolOutcome:
    """Normalize an image result already acquired and retained by the shared ladder."""
    if plain.local_kind != "image":
        return ToolOutcome(
            content_markdown=(
                f"Image view refused: {url} did not resolve to a supported raster image "
                f"(received {plain.content_type or 'unknown content type'})."
            ),
            method="image_local",
            status="error",
        )

    source = run_cache.image_source_for(url) or run_cache.image_source_for(plain.url)
    if source is None:
        return ToolOutcome(
            content_markdown="Image view failed: the shared fetch ladder did not retain image bytes.",
            method="image_local",
            status="error",
        )

    outcome = await view_image_bytes(url, source, crop, state)
    if plain.archive_lead and outcome.status == "ok":
        outcome.content_markdown = f"{plain.archive_lead}\n\n{outcome.content_markdown}"
    return outcome


async def view_image_bytes(
    url: str, source: run_cache.ImageSource, crop: list[int] | tuple[int, ...] | None, state: ImageViewState
) -> ToolOutcome:
    try:
        crop_tuple = _crop_tuple(crop)
        view = await state.normalize(
            source.body,
            source_url=url,
            final_url=source.url,
            crop=crop_tuple,
        )
    except ImageReadError as error:
        return ToolOutcome(
            content_markdown=f"Image view refused: {error.reason}.",
            method="image_local",
            status="error",
        )

    metadata = json.dumps(view.metadata(), ensure_ascii=False, separators=(",", ":"))
    links = list(dict.fromkeys((view.source_url, view.final_url)))
    return ToolOutcome(
        content_markdown=f"image_id={view.image_id}\nmetadata={metadata}",
        links=links,
        method="image_local",
        image_views=[view],
    )
