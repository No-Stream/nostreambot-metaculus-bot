from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, NamedTuple
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError

from metaculus_bot.backtest.live.rigor.passages import method_to_tier, normalize_url
from metaculus_bot.backtest.live.rigor.types import Finding, FindingSupport, RigorState


class FindingsValidation(NamedTuple):
    accepted: list[Finding]
    rejected: list[str]
    lint_rejections: int
    provenance_rejections: int


def _normalize_citation_url(url: str) -> str | None:
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.netloc:
        return None
    return urlunsplit((scheme, parts.netloc.lower(), parts.path.rstrip("/"), parts.query, ""))


def _check_image_provenance(
    finding: Finding, delivered_image_ids: set[str], image_sources: dict[str, set[str]]
) -> str | None:
    if finding.evidence_kind != "image":
        return None
    assert finding.image_id is not None
    if finding.image_id not in delivered_image_ids:
        return f"image_id {finding.image_id!r} was not delivered to the driver on a preceding model turn"
    registered_sources = image_sources.get(finding.image_id, set())
    if finding.source_url not in registered_sources:
        return (
            f"source_url {finding.source_url!r} is not a registered source or final URL for "
            f"image_id {finding.image_id!r}"
        )
    return None


def _stamp_verification_tier(finding: Finding, state: RigorState) -> Finding:
    if finding.supports:
        tiers = [
            method_to_tier(support.retrieved_how)
            if support.content_origin in {"source_text", "structured_data"}
            else "snippet"
            for support in finding.supports
        ]
        tier = "fetched" if tiers and all(item == "fetched" for item in tiers) else "snippet"
    else:
        normalized = normalize_url(finding.source_url)
        tier = state.url_best_tier.get(normalized) if normalized is not None else None
    return finding.model_copy(update={"verification_tier": tier})


def _finding_content_key(finding: Finding) -> str:
    key = finding.model_dump_json(
        exclude={"verification_tier", "finding_id", "replaces_finding_id", "evidence_refs", "supports"}
    )
    if finding.supports:
        semantic_support = [
            (item.source_url, item.quote, item.retrieved_how, item.content_origin, item.clipped)
            for item in finding.supports
        ]
        key += json.dumps(semantic_support, sort_keys=True)
    return key


def bank_findings(state: RigorState, accepted: list[Finding]) -> tuple[int, int]:
    banked = 0
    duplicates = 0
    for finding in accepted:
        key = _finding_content_key(finding)
        stamped = _stamp_verification_tier(finding, state)
        existing_index = state.seen_finding_keys.get(key)
        if finding.replaces_finding_id:
            replaced_index = next(
                (
                    index
                    for index, existing in enumerate(state.findings)
                    if existing.finding_id == finding.replaces_finding_id
                ),
                None,
            )
            if replaced_index is None:
                continue
            state.seen_finding_keys = {
                existing_key: index
                for existing_key, index in state.seen_finding_keys.items()
                if index != replaced_index
            }
            stamped = stamped.model_copy(update={"finding_id": finding.replaces_finding_id})
            state.findings[replaced_index] = stamped
            state.seen_finding_keys[key] = replaced_index
            banked += 1
            continue
        if existing_index is not None:
            duplicates += 1
            continue
        stamped = stamped.model_copy(update={"finding_id": f"finding_{state.next_finding_number}"})
        state.next_finding_number += 1
        state.seen_finding_keys[key] = len(state.findings)
        state.findings.append(stamped)
        banked += 1
    return banked, duplicates


def _materialize_text_proposal(raw: dict[str, Any], state: RigorState) -> tuple[dict[str, Any] | None, str | None]:
    forbidden = {"quote", "retrieved_how", "supports", "verification_tier", "finding_id"} & raw.keys()
    if forbidden:
        return None, f"source evidence fields are code-owned: {', '.join(sorted(forbidden))}"
    refs = raw.get("evidence_refs")
    if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
        return None, "text findings require delivered evidence_refs"
    if len(refs) != len(set(refs)):
        return None, "duplicate evidence_refs; cite each passage once"
    if unknown := [ref for ref in refs if ref not in state.delivered_evidence]:
        return None, f"unknown or undelivered evidence_refs: {', '.join(unknown)}"
    evidence = [state.delivered_evidence[ref] for ref in refs]
    if raw.get("evidence_kind") == "run_python":
        noncomputed = [item.ref for item in evidence if item.retrieval_method != "run_python"]
        if noncomputed:
            return None, (
                f"Non-computed evidence_refs: {', '.join(noncomputed)}. Cite only computed output for run_python "
                "and record page or snippet evidence in a separate text finding."
            )
        if missing := [item.ref for item in evidence if not item.input_sources]:
            return (
                None,
                f"No declared inputs for {', '.join(missing)}. Run the code with input_files and cite its output.",
            )
    source_url = raw.get("source_url")
    if source_url is not None:
        normalized_source_url = _normalize_citation_url(source_url) if isinstance(source_url, str) else None
        cited_sources = {
            _normalize_citation_url(url) for item in evidence for url in (item.source_url, *item.input_sources.values())
        }
        if normalized_source_url not in cited_sources:
            return None, "source_url disagrees with every cited evidence_ref source"
    return {
        **raw,
        "source_url": evidence[0].source_url,
        "quote": evidence[0].text,
        "retrieved_how": evidence[0].retrieval_method,
        "supports": [
            FindingSupport(
                source_url=item.source_url,
                quote=item.text,
                retrieved_how=item.retrieval_method,
                content_origin=item.content_origin,
                evidence_ref=item.ref,
                clipped=item.clipped,
            ).model_dump()
            for item in evidence
        ],
    }, None


def _finding_provenance_reason(
    finding: Finding, state: RigorState, delivered_image_ids: set[str], image_sources: dict[str, set[str]]
) -> str | None:
    if finding.replaces_finding_id and finding.replaces_finding_id not in {
        existing.finding_id for existing in state.findings
    }:
        return "replaces_finding_id is not a banked finding identity"
    if finding.replaces_finding_id:
        duplicate_index = state.seen_finding_keys.get(_finding_content_key(finding))
        if duplicate_index is not None and state.findings[duplicate_index].finding_id != finding.replaces_finding_id:
            return "replacement content already belongs to another current finding; cite that finding or revise the proposal"
    return _check_image_provenance(finding, delivered_image_ids, image_sources)


def _project_finding_identity(finding: Finding, index: int, owners: dict[str, str | None]) -> str | None:
    content_key = _finding_content_key(finding)
    if finding.replaces_finding_id:
        if owners.get(content_key) not in {None, finding.replaces_finding_id}:
            return "replacement content already belongs to another current finding; cite that finding or revise the proposal"
        for key, owner in list(owners.items()):
            if owner == finding.replaces_finding_id:
                del owners[key]
        owners[content_key] = finding.replaces_finding_id
    else:
        owners.setdefault(content_key, f"pending_{index}")
    return None


def validate_findings(
    raw: Any,
    state: RigorState,
    *,
    label: str,
    delivered_image_ids: set[str],
    image_sources: dict[str, set[str]],
) -> FindingsValidation:
    if raw is None:
        return FindingsValidation([], [], 0, 0)
    if not isinstance(raw, list):
        return FindingsValidation([], [f"{label} must be a list"], 0, 0)

    accepted: list[Finding] = []
    rejected: list[str] = []
    lint_rejections = 0
    provenance_rejections = 0
    projected_key_owners = {_finding_content_key(finding): finding.finding_id for finding in state.findings}
    for index, raw_finding in enumerate(raw):
        if not isinstance(raw_finding, dict):
            rejected.append(f"{label}[{index}] invalid: expected an object")
            continue
        if raw_finding.get("evidence_kind", "text") in ("text", "run_python"):
            proposal, reason = _materialize_text_proposal(raw_finding, state)
            if reason is not None:
                provenance_rejections += 1
                rejected.append(f"{label}[{index}] rejected: {reason}")
                continue
            assert proposal is not None
            candidate = proposal
        else:
            candidate = raw_finding
        try:
            finding = Finding.model_validate(candidate)
        except ValidationError as exc:
            rejected.append(f"{label}[{index}] invalid: {exc.errors()[0]['msg']}")
            continue
        violations = detachment_lint(finding)
        if violations:
            lint_rejections += 1
            rejected.append(f"{label}[{index}] rejected: {'; '.join(violations)}")
            continue
        provenance_reason = _finding_provenance_reason(
            finding, state, delivered_image_ids, image_sources
        ) or _project_finding_identity(finding, index, projected_key_owners)
        if provenance_reason is not None:
            provenance_rejections += 1
            rejected.append(f"{label}[{index}] rejected: {provenance_reason}")
            continue
        accepted.append(finding)
    return FindingsValidation(accepted, rejected, lint_rejections, provenance_rejections)


_BANNED_REGISTER_PATTERNS: tuple[str, ...] = (
    r"likely",
    r"unlikely",
    r"probably",
    r"probable",
    r"suggests",
    r"indicates that",
    r"we believe",
    r"we expect",
    r"expected to (?:win|pass|fail|resolve)",
    r"points to (?:a|the)",
    r"this implies",
    r"bullish",
    r"bearish",
    r"i think",
    r"in our view",
    r"odds are",
)
_BANNED_REGISTER_RE = re.compile(r"\b(?:" + "|".join(_BANNED_REGISTER_PATTERNS) + r")\b", re.IGNORECASE)

_DERIVED_ANALYSIS_LABEL = "Derived analysis (arithmetic from quoted sources)"

_FETCHED_CORRECTIONS_HEADER = "### ⚠ Driver-reported corrections to the briefing"
_FETCHED_CORRECTIONS_BANNER = (
    "Compare these claims with the briefing and each cited excerpt; source attribution does not verify interpretation."
)
_DEMOTED_HEADER = "### ⚠ Driver-reported corrections (limited evidence)"
_DEMOTED_BANNER = "These claims rely partly on snippets or generated answers; recheck the underlying sources."
PENDING_LEADS_START_MARKER = "<!-- RESEARCH_PENDING_LEADS_START -->"
PENDING_LEADS_END_MARKER = "<!-- RESEARCH_PENDING_LEADS_END -->"


def _attributed(match: re.Match[str], finding: Finding) -> bool:
    claim = finding.claim
    quotes = r""""[^"]*"|“[^”]*”|(?<!\w)'[^']*'(?!\w)|\u2018[^\u2019]*\u2019"""
    if any(span.start() < match.start() and match.end() < span.end() for span in re.finditer(quotes, claim)):
        return True
    before = re.search(r"\w+\W*$", claim[: match.start()])
    after = re.match(r"\s+\w+", claim[match.end() :])
    start = before.start() if before else match.start()
    end = match.end() + (after.end() if after else 0)
    window = " ".join(claim[start:end].casefold().split())
    pattern = re.compile(r"\b" + re.escape(window) + r"\b")
    return any(pattern.search(" ".join(s.quote.casefold().split())) for s in finding.supports)


def detachment_lint(finding: Finding) -> list[str]:
    violations: list[str] = []
    authored_fields = [("claim", finding.claim), ("topic", finding.topic)]
    if finding.visual_observation is not None:
        authored_fields.append(("visual_observation", finding.visual_observation))
    for field_name, value in authored_fields:
        for match in _BANNED_REGISTER_RE.finditer(value):
            if field_name == "claim" and _attributed(match, finding):
                continue
            violations.append(f"{field_name} contains banned register {match.group()!r}")
    return violations


def _quote_lines(quote: str) -> list[str]:
    return [f"> {line}" if line else ">" for line in quote.splitlines() or [""]]


def _retrieved_how_line(finding: Finding) -> str:
    if finding.verification_tier is None:
        return f"Retrieved how: {finding.retrieved_how}"
    return f"Retrieved how: {finding.retrieved_how} [verification: {finding.verification_tier}]"


def _finding_body_lines(finding: Finding, *, include_tier: bool) -> list[str]:
    body: list[str] = []
    if finding.derivation:
        body.append(_DERIVED_ANALYSIS_LABEL)
    body.append(f"Claim: {finding.claim}")
    if finding.finding_id:
        body.append(f"Finding ID: {finding.finding_id}")
    if finding.evidence_kind == "image":
        body.append(f"Image ID: {finding.image_id}")
        body.append(
            "Visual observation (driver-reported from delivered pixels; transcribed/estimated as stated): "
            f"{finding.visual_observation}"
        )
    else:
        if finding.supports:
            for support in finding.supports:
                body.append(f"Source: {support.source_url}")
                origin_label = support.content_origin.replace("_", " ")
                clipping = "; clipped visible excerpt" if support.clipped else ""
                body.append(f"Evidence ({origin_label}; {support.retrieved_how}; {support.evidence_ref}{clipping}):")
                body.extend(_quote_lines(support.quote))
        else:
            body.append(f"Source: {finding.source_url}")
            body.append("Quote:")
            body.extend(_quote_lines(finding.quote))
    if finding.evidence_kind == "image":
        body.append(f"Source: {finding.source_url}")
    if finding.derivation:
        body.append(f"Derivation: {finding.derivation}")
    body.append(f"Date: {finding.date}")
    if not finding.supports:
        body.append(_retrieved_how_line(finding) if include_tier else f"Retrieved how: {finding.retrieved_how}")
    return body


def _append_correction_block(lines: list[str], header: str, banner: str, corrections: list[Finding]) -> None:
    lines.append("")
    lines.append(header)
    lines.append(banner)
    lines.append("")
    for finding in corrections:
        lines.extend(_finding_body_lines(finding, include_tier=False))
        lines.append("")
    lines.pop()


def render_findings(findings: list[Finding], pending_leads: list[str]) -> str:
    if not findings and not pending_leads:
        return ""

    fetched_corrections = [f for f in findings if f.discrepancy and f.verification_tier == "fetched"]
    demoted_corrections = [f for f in findings if f.discrepancy and f.verification_tier != "fetched"]
    grouped: dict[str, list[Finding]] = defaultdict(list)
    for finding in findings:
        if finding.discrepancy:
            continue
        grouped[finding.topic].append(finding)

    lines = ["## Agentic Research Findings"]
    if fetched_corrections:
        _append_correction_block(lines, _FETCHED_CORRECTIONS_HEADER, _FETCHED_CORRECTIONS_BANNER, fetched_corrections)
    if demoted_corrections:
        _append_correction_block(lines, _DEMOTED_HEADER, _DEMOTED_BANNER, demoted_corrections)

    for topic in sorted(grouped):
        lines.append("")
        lines.append(f"### {topic}")
        for finding in grouped[topic]:
            lines.extend(_finding_body_lines(finding, include_tier=True))
            lines.append("")
        lines.pop()

    if pending_leads:
        lines.append("")
        lines.append(PENDING_LEADS_START_MARKER)
        lines.append("Pending leads:")
        for lead in pending_leads:
            lines.append(f"- {lead}")
        lines.append(PENDING_LEADS_END_MARKER)

    return "\n".join(lines)
