"""Build saved inputs for replaying peer forecasters."""

import base64
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from forecasting_tools import MetaculusQuestion

from metaculus_bot.research.image_assets import ImageView


def make_snapshot(
    question: MetaculusQuestion,
    member_research: str,
    chart_b64: str | None,
    peer_images: tuple[ImageView, ...],
) -> dict[str, Any]:
    images = []
    for image in peer_images:
        data = asdict(image)
        data["png_bytes"] = base64.b64encode(image.png_bytes).decode("ascii")
        images.append(data)
    return {
        "question_type": type(question).__name__,
        "question": question.model_dump(mode="json"),
        "as_of": datetime.now(UTC).isoformat(),
        "member_research": member_research,
        "chart_b64": chart_b64,
        "peer_images": images,
    }
