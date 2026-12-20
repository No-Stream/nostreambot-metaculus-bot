"""Capture and replay the inputs received by the peer forecasters."""

from __future__ import annotations

import asyncio
import base64
from datetime import datetime
from typing import Any

from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
    ReasonedPrediction,
)
from forecasting_tools.data_models.data_organizer import PredictionTypes
from forecasting_tools.data_models.questions import DateQuestion, DiscreteQuestion

from metaculus_bot import prompts
from metaculus_bot.backtest.peer_snapshot import make_snapshot as make_snapshot
from metaculus_bot.backtest.prompting import prompt_clock
from metaculus_bot.forecaster import TemplateForecaster
from metaculus_bot.research.image_assets import ImageView

_QUESTION_TYPES = {
    cls.__name__: cls
    for cls in (BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DiscreteQuestion, DateQuestion)
}


def question_from_snapshot(snapshot: dict[str, Any]) -> MetaculusQuestion:
    return _QUESTION_TYPES[snapshot["question_type"]].model_validate(snapshot["question"])


def _images_from_snapshot(snapshot: dict[str, Any]) -> tuple[ImageView, ...]:
    images = []
    for raw in snapshot["peer_images"]:
        data = dict(raw)
        data["png_bytes"] = base64.b64decode(data["png_bytes"], validate=True)
        data["parent_page_urls"] = tuple(data["parent_page_urls"])
        if data["crop"] is not None:
            data["crop"] = tuple(data["crop"])
        images.append(ImageView(**data))
    return tuple(images)


async def replay_peers(
    bot: TemplateForecaster, snapshot: dict[str, Any]
) -> list[ReasonedPrediction[PredictionTypes] | BaseException]:
    """Return every peer outcome in roster order so the probe can save partial results before raising."""
    question = question_from_snapshot(snapshot)
    as_of = datetime.fromisoformat(snapshot["as_of"])
    images = _images_from_snapshot(snapshot)
    notepad = await bot._initialize_notepad(question)
    async with bot._note_pad_lock:
        bot._note_pads.append(notepad)
    try:
        with prompt_clock(lambda q: prompts.forecasting_window_at(q, as_of), as_of.strftime("%Y-%m-%d")):
            return await asyncio.gather(
                *(
                    bot._forecaster_with_soft_deadline(
                        question,
                        snapshot["member_research"],
                        llm,
                        qid=question.id_of_question,
                        chart_b64=snapshot["chart_b64"],
                        peer_images=images,
                    )
                    for llm in bot._forecaster_llms
                ),
                return_exceptions=True,
            )
    finally:
        await bot._remove_notepad(question)
