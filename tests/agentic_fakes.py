"""Scripted responses for the agentic research and forecast tests."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from typing import Any

from metaculus_bot.research.agentic.types import LoopConfig, ToolSpec


def tool_spec(name: str, handler: Any, *, timeout_s: float = 0.1) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"{name} description",
        parameters={"type": "object", "properties": {}, "additionalProperties": True},
        handler=handler,
        timeout_s=timeout_s,
    )


def loop_config(
    *,
    model: str = "openai/gpt-5.6-luna",
    reasoning_effort: str = "medium",
    max_tool_calls: int = 14,
    wall_deadline_s: float = 1.0,
    conclude_threshold_s: float = 0.1,
    max_result_chars: int = 8000,
    max_steps: int = 5,
) -> LoopConfig:
    return LoopConfig(
        model=model,
        reasoning_effort=reasoning_effort,
        max_tool_calls=max_tool_calls,
        wall_deadline_s=wall_deadline_s,
        conclude_threshold_s=conclude_threshold_s,
        max_result_chars=max_result_chars,
        max_steps=max_steps,
    )


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction
    type: str = "function"


@dataclass
class FakeMessage:
    content: str | None
    tool_calls: list[FakeToolCall] | None = None

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        result = asdict(self)
        return {key: value for key, value in result.items() if not exclude_none or value is not None}


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeResponse:
    choices: list[FakeChoice]
    usage: dict[str, Any] | None = None


def tool_call(tool_id: str, name: str, arguments: dict[str, Any] | None = None) -> FakeToolCall:
    return FakeToolCall(tool_id, FakeFunction(name=name, arguments=json.dumps(arguments or {})))


def prior_call(tool_id: str = "pre") -> FakeToolCall:
    return tool_call(tool_id, "private_forecast", {"question_type": "binary", "posterior_prob": 0.375})


def response(
    content: str | None = "", tool_calls: list[FakeToolCall] | None = None, usage: dict[str, Any] | None = None
) -> FakeResponse:
    return FakeResponse(choices=[FakeChoice(message=FakeMessage(content=content, tool_calls=tool_calls))], usage=usage)


class FakeLlm:
    """Scripted llm_call double; records every invocation.

    ``calls`` entries hold the messages and tools offered.
    deep-copied at call time so append-only-transcript assertions compare
    genuine snapshots rather than aliased lists.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> Any:
        self.calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        if not self._responses:
            raise AssertionError("FakeLlm ran out of scripted responses")
        response_or_exc = self._responses.pop(0)
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc
