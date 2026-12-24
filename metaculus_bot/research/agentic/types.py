"""Contracts for research tools, session telemetry and forecasting handoff."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from metaculus_bot.constants import (
    GAP_FILL_V2_CONCLUDE_THRESHOLD,
    GAP_FILL_V2_MAX_TOOL_CALLS,
    GAP_FILL_V2_WALL_DEADLINE,
)
from metaculus_bot.research.image_assets import ImageView

if TYPE_CHECKING:
    from metaculus_bot.research.agentic.llm import LlmCall
    from metaculus_bot.research.workspace import PythonWorkspace


class SourcedText(BaseModel):
    source_url: str
    text: str

    model_config = {"frozen": True}


class ToolOutcome(BaseModel):
    content_markdown: str
    links: list[str] = Field(default_factory=list)
    sourced_texts: list[SourcedText] = Field(default_factory=list)
    method: str = ""
    status: str = "ok"
    error_type: str | None = None
    truncated: bool = False
    image_views: list[ImageView] = Field(default_factory=list)
    local_file: str | None = None

    model_config = {"arbitrary_types_allowed": True}


@dataclass(frozen=True, slots=True)
class ToolEvent:
    call_id: str
    name: str
    arguments: dict[str, Any] | str
    status: str
    method: str


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[ToolOutcome]]
    timeout_s: float | None


@dataclass(slots=True)
class LoopConfig:
    """The loop's knobs; the budget defaults derive from the constants the seam passes in, so the two cannot disagree."""

    model: str
    reasoning_effort: str = "medium"
    route: Literal["openrouter", "anthropic"] = "openrouter"
    max_tool_calls: int = GAP_FILL_V2_MAX_TOOL_CALLS
    wall_deadline_s: float = GAP_FILL_V2_WALL_DEADLINE
    conclude_threshold_s: float = GAP_FILL_V2_CONCLUDE_THRESHOLD
    max_result_chars: int = 8000
    max_steps: int = 55
    # The question ref the transport stamps on each call's ledger metadata, so PROMPT_SIZE_ALERT can name it.
    question_ref: str | None = None
    remaining_research_s: Callable[[], float] | None = None
    bin_labels: tuple[str, ...] | None = None


@dataclass(slots=True)
class CallUsage:
    step: int
    prompt_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    completion_tokens: int
    tool_calls: int


@dataclass(slots=True)
class LoopTelemetry:
    """One research attempt. See RESEARCH_SESSION in docs/telemetry_markers.md."""

    model: str = ""
    steps: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    per_call_usage: list[CallUsage] = field(default_factory=list)
    tool_calls: int = 0
    per_tool_counts: dict[str, int] = field(default_factory=dict)
    tool_errors: dict[str, list[str]] = field(default_factory=dict)
    rendered_fetches: int = 0
    dup_tool_calls: int = 0
    deadline_hit: bool = False
    phase_interrupted: bool = False
    refusal: bool = False
    concluded_early: bool = False
    wall_s: float = 0.0
    pre_forecast: str = "missing"
    stop_reason: str = ""
    # None on a healthy run AND on a deadline hit; the one field that tells a step-0 crash from an idle run.
    error: str | None = None


@dataclass(slots=True)
class ContinuationContext:
    messages: list[dict[str, Any]]
    tools_json: list[dict[str, Any]]
    llm_call: LlmCall
    driver_model: str
    workspace: PythonWorkspace | None = None
    _temp_dir: TemporaryDirectory[str] | None = None
    # What the forecast turn needs to keep researching: the loop's own tools and the images its transport resolves.
    config: LoopConfig | None = None
    tools_by_name: dict[str, ToolSpec] = field(default_factory=dict)
    tool_observer: Callable[[str, dict[str, Any], ToolOutcome], None] | None = None
    image_views: dict[str, ImageView] = field(default_factory=dict)
    image_sources: dict[str, set[str]] = field(default_factory=dict)
    # Research done during the forecast turn, as the peers will see it.
    late_research: list[str] = field(default_factory=list)
    late_images: list[ImageView] = field(default_factory=list)
    # The HTTP session the tools were built on; it has to outlive the loop.
    resources: AsyncExitStack = field(default_factory=AsyncExitStack)

    def take_workspace(self, workspace: PythonWorkspace, directory: TemporaryDirectory[str] | None) -> None:
        if directory is not None and self._temp_dir is not None:
            raise ValueError("Continuation already owns a workspace directory")
        self.workspace = workspace
        if directory is not None:
            self._temp_dir = directory

    async def cleanup(self) -> None:
        workspace = self.workspace
        try:
            if workspace is not None:
                await workspace.aclose()
        finally:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None
            await self.resources.aclose()
        self.workspace = None


@dataclass(slots=True)
class ResearchLoopResult:
    driver_model: str
    exit_cause: str
    findings: str
    peer_transcript: str
    continuation_context: ContinuationContext | None
    peer_images: list[ImageView] = field(default_factory=list)
    briefing: str | None = None
    phase_interrupted: bool = False


@dataclass(frozen=True, slots=True)
class ProtocolCounters:
    plan_nudges: int = 0
    conclude_gate_rejections: int = 0
    findings_rejections: int = 0
    lint_rejections: int = 0
    provenance_rejections: int = 0
    findings_banked: int = 0


@dataclass(slots=True)
class LoopResult:
    findings_markdown: str
    telemetry: LoopTelemetry
    transcript: list[dict[str, Any]]
    continuation_context: ContinuationContext | None = None
    peer_images: list[ImageView] = field(default_factory=list)
    # Unique pixel payloads plus all source/final URL aliases needed by the asset manifest.
    image_views: list[ImageView] = field(default_factory=list)
    image_sources: dict[str, list[str]] = field(default_factory=dict)
    # Every distinct byte-free source/crop observation, even when multiple inputs normalize to one PNG.
    image_observations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    initial_files: str = ""
    pre_research_forecast: dict[str, Any] | None = None
    protocol_archive: dict[str, Any] = field(default_factory=dict)
    protocol_counters: ProtocolCounters = field(default_factory=ProtocolCounters)
    tool_events: list[ToolEvent] = field(default_factory=list)
    raw_messages: list[dict[str, Any]] = field(default_factory=list)
