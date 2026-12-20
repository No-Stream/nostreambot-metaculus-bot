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


def external_tool_schemas(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [_tool_schema(tool.name, tool.description, tool.parameters) for tool in tools]


def _tool_schemas(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    private_forecast = _tool_schema(
        PRIVATE_FORECAST,
        "On your first turn, submit the full STRUCTURED FORECAST object. During research, you may privately "
        "update any part of your forecast or give a brief explanation on its own. Peers never see these calls.",
        {
            "type": "object",
            "properties": {
                "question_type": {"type": "string"},
                "explanation": {"type": "string", "description": "Optional brief explanation of your assessment."},
                "posterior_prob": {"type": "number"},
                "option_probs": {"type": "object"},
                "declared_percentiles": {"type": "object"},
                "prob_below_lower_bound": {"type": "number"},
                "prob_above_upper_bound": {"type": "number"},
                "bin_probs": {"type": "object"},
            },
            "minProperties": 1,
            "additionalProperties": True,
        },
    )
    return [private_forecast, *external_tool_schemas(tools)]
