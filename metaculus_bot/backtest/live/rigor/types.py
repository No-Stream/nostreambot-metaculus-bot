from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class EvidencePassage(BaseModel):
    source_url: str
    text: str
    retrieval_method: str
    content_origin: Literal["source_text", "structured_data", "provider_summary", "generated_answer"]
    input_sources: dict[str, str] = Field(default_factory=dict)
    code: str = Field(default="", exclude=True)
    clipped: bool = False
    source_start_char: int | None = None
    source_end_char: int | None = None
    model_config = {"frozen": True}


class DeliveredEvidence(EvidencePassage):
    ref: str
    tool_call_id: str


class FindingSupport(BaseModel):
    source_url: str
    quote: str
    retrieved_how: str
    content_origin: Literal["source_text", "structured_data", "provider_summary", "generated_answer"]
    evidence_ref: str
    clipped: bool = False
    model_config = {"frozen": True}


class Finding(BaseModel):
    claim: str
    source_url: str
    quote: str = ""
    date: str = ""
    retrieved_how: str = ""
    topic: str = "general"
    discrepancy: bool = False
    derivation: str | None = None
    verification_tier: Literal["fetched", "snippet"] | None = None
    evidence_kind: Literal["text", "image", "run_python"] = "text"
    image_id: str | None = None
    visual_observation: str | None = None
    finding_id: str | None = None
    replaces_finding_id: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    supports: list[FindingSupport] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence(self) -> Finding:
        if self.evidence_kind != "image" and not self.quote and not self.evidence_refs:
            raise ValueError("text evidence requires quote")
        if self.evidence_kind == "image":
            if not self.image_id:
                raise ValueError("image evidence requires image_id")
            if not self.visual_observation or not self.visual_observation.strip():
                raise ValueError("image evidence requires visual_observation")
        return self


class PlannedGap(BaseModel):
    id: str
    question: str
    why_decision_relevant: str = ""


class ResearchPlan(BaseModel):
    dry_run_forecast: dict[str, Any] | None = None
    sensitive_assumptions: list[str] = Field(default_factory=list)
    gaps: list[PlannedGap] = Field(default_factory=list)


GapStatus = Literal["resolved", "unresolved_parked", "not_decision_relevant_on_inspection"]


class GapAccountingEntry(BaseModel):
    gap_id: str
    actions_taken: str = ""
    status: GapStatus = "resolved"


@dataclass
class RigorState:
    research_plan: ResearchPlan | None = None
    plan_nudges: int = 0
    plan_skipped: bool = False
    findings: list[Finding] = field(default_factory=list)
    seen_finding_keys: dict[str, int] = field(default_factory=dict)
    pending_leads: list[str] = field(default_factory=list)
    delivered_evidence: dict[str, DeliveredEvidence] = field(default_factory=dict)
    next_evidence_number: int = 1
    next_finding_number: int = 1
    url_best_tier: dict[str, str] = field(default_factory=dict)
    nudged_for_no_action: bool = False
    explicit_conclude: bool = False
    conclude_gate_rejections: int = 0
    lint_rejections: int = 0
    provenance_rejections: int = 0
    rejections: list[dict[str, Any]] = field(default_factory=list)
