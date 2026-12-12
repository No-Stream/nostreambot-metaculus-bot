from __future__ import annotations

from typing import Any

from metaculus_bot.research.agentic.types import ToolSpec

RUN_PYTHON_PARAMETERS = {
    "type": "object",
    "properties": {"code": {"type": "string"}},
    "required": ["code"],
    "additionalProperties": False,
}

PRIVATE_FORECAST = "private_forecast"


def _tool_schema(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _tool_schemas(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    prior = _tool_schema(
        PRIVATE_FORECAST,
        "Your first-turn private estimate. Pass the STRUCTURED FORECAST object itself. Other forecasters never see this call.",
        {
            "type": "object",
            "properties": {
                "question_type": {"type": "string"},
                "posterior_prob": {"type": "number"},
                "option_probs": {"type": "object"},
                "declared_percentiles": {"type": "object"},
                "prob_below_lower_bound": {"type": "number"},
                "prob_above_upper_bound": {"type": "number"},
                "bin_probs": {"type": "object"},
            },
            "required": ["question_type"],
            "additionalProperties": True,
        },
    )
    return [prior, *[_tool_schema(tool.name, tool.description, tool.parameters) for tool in tools]]
