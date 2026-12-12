from __future__ import annotations

import base64
import io
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from metaculus_bot.research.agentic import llm as agentic_llm
from metaculus_bot.research.agentic.image_messages import bind_image_materialization, image_reference_message
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.image_assets import ImageView
from tests.agentic_fakes import FakeLlm
from tests.agentic_fakes import loop_config as _config
from tests.agentic_fakes import prior_call as _prior_call
from tests.agentic_fakes import response as _response
from tests.agentic_fakes import tool_call as _tool_call
from tests.agentic_fakes import tool_spec as _tool_spec


def _image(
    source_url: str,
    *,
    final_url: str | None = None,
    image_id: str = "pixel-sha",
    parent_page_urls: tuple[str, ...] = (),
    source_sha256: str = "source-sha",
    original_width: int = 640,
    original_height: int = 480,
    crop: tuple[int, int, int, int] | None = None,
) -> ImageView:
    return ImageView(
        image_id=image_id,
        source_url=source_url,
        final_url=final_url or source_url,
        source_sha256=source_sha256,
        original_width=original_width,
        original_height=original_height,
        width=640,
        height=480,
        crop=crop,
        png_bytes=_png_bytes(),
        parent_page_urls=parent_page_urls,
    )


def _png_bytes() -> bytes:
    with io.BytesIO() as output:
        Image.new("RGB", (640, 480), (37, 89, 144)).save(output, format="PNG")
        return output.getvalue()


def _image_blocks(call: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        block
        for message in call["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "image_url"
    ]


def _image_blocks_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        block
        for message in messages
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "image_url"
    ]


@pytest.mark.asyncio
async def test_image_follows_all_tool_messages_and_reaches_same_driver_next_turn() -> None:
    image = _image("https://charts.example/a.png")

    async def view_image(**_: Any) -> ToolOutcome:
        return ToolOutcome(
            content_markdown="image_id=pixel-sha source=https://charts.example/a.png",
            method="image_local",
            image_views=[image],
        )

    fake_llm = FakeLlm(
        [
            _response(tool_calls=[_prior_call()]),
            _response(
                tool_calls=[
                    _tool_call("view1", "view_image", {"url": image.source_url}),
                    _tool_call("search1", "search_web", {"query": "chart context"}),
                ]
            ),
            _response("Report"),
        ]
    )

    async def search_web(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="context", method="search")

    result = await run_agentic_loop(
        "system",
        "brief",
        [_tool_spec("view_image", view_image), _tool_spec("search_web", search_web)],
        _config(),
        llm_call=fake_llm,
    )

    roles_after_batch = [message["role"] for message in result.transcript[5:8]]
    assert result.peer_images == [image]
    assert roles_after_batch == ["tool", "tool", "user"]
    reference_message = result.transcript[7]
    assert reference_message["content"][-1] == {"type": "image_reference", "image_id": image.image_id}
    materialized_images = _image_blocks(fake_llm.calls[2])
    assert len(materialized_images) == 1
    encoded_image = materialized_images[0]["image_url"]["url"].partition(",")[2]
    with Image.open(io.BytesIO(base64.b64decode(encoded_image))) as decoded:
        assert decoded.size == (640, 480)
        assert decoded.getpixel((0, 0)) == (37, 89, 144)
    assert fake_llm.calls[2]["tools"] == fake_llm.calls[1]["tools"]


@pytest.mark.asyncio
async def test_duplicate_pixels_attach_once_and_retain_all_source_aliases() -> None:
    first = _image(
        "https://charts.example/a.png",
        final_url="https://cdn.example/chart.png",
        parent_page_urls=("https://agency.example/report",),
    )
    alias = _image(
        "https://mirror.example/a.png",
        image_id=first.image_id,
        parent_page_urls=("https://mirror.example/report",),
        source_sha256="different-source-sha",
        original_width=1280,
        original_height=960,
        crop=(0, 0, 640, 480),
    )

    async def view_image(url: str) -> ToolOutcome:
        image = first if "charts.example" in url else alias
        return ToolOutcome(
            content_markdown=f"image_id={image.image_id} source={url}", method="image_local", image_views=[image]
        )

    fake_llm = FakeLlm(
        [
            _response(tool_calls=[_prior_call()]),
            _response(
                tool_calls=[
                    _tool_call("view1", "view_image", {"url": first.source_url}),
                    _tool_call("view2", "view_image", {"url": alias.source_url}),
                    _tool_call("view3", "view_image", {"url": first.source_url}),
                ]
            ),
            _response("Report"),
        ]
    )

    result = await run_agentic_loop(
        "system",
        "brief",
        [_tool_spec("view_image", view_image)],
        _config(),
        llm_call=fake_llm,
    )

    assert [view.image_id for view in result.image_views] == [first.image_id]
    assert result.image_sources == {
        first.image_id: sorted({first.source_url, first.final_url, alias.source_url, alias.final_url})
    }
    assert result.image_views[0].parent_page_urls == (
        "https://agency.example/report",
        "https://mirror.example/report",
    )
    assert [observation["source_sha256"] for observation in result.image_observations[first.image_id]] == [
        "source-sha",
        "different-source-sha",
    ]
    assert [observation["crop"] for observation in result.image_observations[first.image_id]] == [
        None,
        (0, 0, 640, 480),
    ]
    assert len(_image_blocks(fake_llm.calls[2])) == 1


@pytest.mark.asyncio
async def test_default_transport_receives_materialized_pixels_without_mutating_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _image("https://charts.example/a.png")
    acompletion = AsyncMock(return_value={"ok": True})
    monkeypatch.setattr(agentic_llm, "acompletion", acompletion)
    monkeypatch.setattr(agentic_llm, "should_route_via_donated_key", lambda model: False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    references = [image_reference_message([image.image_id])]
    call = bind_image_materialization(
        agentic_llm.build_default_llm_call(_config()),
        {image.image_id: image},
        {image.image_id: {image.source_url}},
    )

    await call(references, None)

    assert acompletion.await_args is not None
    acompletion.assert_awaited_once()
    assert acompletion.await_args.kwargs["model"]
    provider_messages = acompletion.await_args.kwargs["messages"]
    image_block = provider_messages[0]["content"][-1]
    assert image_block["type"] == "image_url"
    encoded_image = image_block["image_url"]["url"].partition(",")[2]
    with Image.open(io.BytesIO(base64.b64decode(encoded_image))) as decoded:
        assert decoded.size == (640, 480)
        assert decoded.getpixel((0, 0)) == (37, 89, 144)
    assert references[0]["content"][-1] == {"type": "image_reference", "image_id": image.image_id}


@pytest.mark.asyncio
async def test_continuation_context_keeps_refs_and_transport_receives_pixels() -> None:
    image = _image("https://charts.example/a.png")

    async def view_image(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="image metadata", method="image_local", image_views=[image])

    ghost_text = '```json\n{"question_type":"binary","posterior_prob":0.5}\n```'
    fake_llm = FakeLlm(
        [
            _response(tool_calls=[_prior_call()]),
            _response(tool_calls=[_tool_call("view", "view_image", {"url": image.source_url})]),
            _response("Report"),
            _response(content=ghost_text),
            _response(content=ghost_text),
        ]
    )
    result = await run_agentic_loop(
        "system",
        "brief",
        [_tool_spec("view_image", view_image)],
        _config(),
        llm_call=fake_llm,
    )
    assert result.continuation_context is not None

    context = result.continuation_context
    await context.llm_call([*context.messages, {"role": "user", "content": "forecast"}], context.tools_json)

    continuation_images = _image_blocks(fake_llm.calls[3])
    assert len(continuation_images) == 1
    encoded_image = continuation_images[0]["image_url"]["url"].partition(",")[2]
    with Image.open(io.BytesIO(base64.b64decode(encoded_image))) as decoded:
        assert decoded.size == (640, 480)
        assert decoded.getpixel((0, 0)) == (37, 89, 144)
    assert any(
        block.get("type") == "image_reference"
        for message in result.continuation_context.messages
        if isinstance(message.get("content"), list)
        for block in message["content"]
    )
    assert not _image_blocks_from_messages(result.continuation_context.messages)
    assert not _image_blocks_from_messages(result.transcript)
