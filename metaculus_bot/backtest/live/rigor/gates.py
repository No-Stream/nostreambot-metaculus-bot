import re
from typing import Any

from pydantic import ValidationError

from metaculus_bot.backtest.live.rigor.types import GapAccountingEntry, PlannedGap, RigorState
from metaculus_bot.constants import RESEARCH_PROTOCOL_BENCH_FETCH_FLOOR

PLAN_REQUIRED_NUDGE = (
    "call set_research_plan first — register your dry-run forecast, sensitive "
    "assumptions, and ranked research gaps before using any research tool"
)


def coerce_pending_leads(raw_pending_leads: Any) -> tuple[list[str], list[str]]:
    if raw_pending_leads is None:
        return [], []
    if not isinstance(raw_pending_leads, list):
        return [], ["pending_leads must be a list of strings"]

    pending_leads: list[str] = []
    issues: list[str] = []
    for index, item in enumerate(raw_pending_leads):
        if isinstance(item, str):
            pending_leads.append(item)
        else:
            issues.append(f"pending_leads[{index}] invalid: expected string")
    return pending_leads, issues


def coerce_planned_gaps(raw: Any, *, max_gaps: int) -> tuple[list[PlannedGap], list[str]]:
    if raw is None or not isinstance(raw, list):
        return [], ["gaps must be a list of {id, question, why_decision_relevant}"]
    gaps: list[PlannedGap] = []
    issues: list[str] = []
    for index, raw_gap in enumerate(raw):
        try:
            gaps.append(PlannedGap.model_validate(raw_gap))
        except ValidationError as exc:
            issues.append(f"gaps[{index}] invalid: {exc.errors()[0]['msg']}")
    if len(gaps) > max_gaps:
        issues.append(f"kept the top {max_gaps} of {len(gaps)} gaps (ranked); dropped the rest")
        gaps = gaps[:max_gaps]
    return gaps, issues


_FETCH_ACTION_RE = re.compile(r"(?<!not )\b(?:fetch(?:ed|es|ing)?|read(?:s|ing|_document)?)\b", re.IGNORECASE)


def _coerce_gap_accounting(raw_accounting: Any) -> list[GapAccountingEntry]:
    if not isinstance(raw_accounting, list):
        return []
    entries: list[GapAccountingEntry] = []
    for raw_entry in raw_accounting:
        try:
            entries.append(GapAccountingEntry.model_validate(raw_entry))
        except ValidationError:
            continue
    return entries


def conclude_gate_debts(state: RigorState, arguments: dict[str, Any], *, external_calls: int) -> list[str]:
    plan = state.research_plan
    if not plan or not plan.gaps:
        return (
            []
            if state.plan_skipped
            else ["no research plan was set — call set_research_plan with ranked gaps before concluding"]
        )
    entries = _coerce_gap_accounting(arguments.get("gap_accounting"))
    gaps = plan.gaps
    debts: list[str] = []

    accounted_ids = {entry.gap_id for entry in entries}
    missing_ids = [gap.id for gap in gaps if gap.id not in accounted_ids]
    if missing_ids:
        debts.append(f"gap_accounting is missing entries for gap(s): {', '.join(missing_ids)}")

    if external_calls < len(gaps):
        debts.append(
            f"only {external_calls} external tool call(s) made for {len(gaps)} plan gap(s) — "
            "research each gap at least once before concluding"
        )

    fetches_reads = sum(1 for tier in state.url_best_tier.values() if tier == "fetched")
    entry_by_id = {entry.gap_id: entry for entry in entries}
    uncited = [
        gap.id
        for gap in gaps[:2]
        if gap.id not in entry_by_id or not _FETCH_ACTION_RE.search(entry_by_id[gap.id].actions_taken)
    ]
    if fetches_reads < RESEARCH_PROTOCOL_BENCH_FETCH_FLOOR and (uncited or not fetches_reads):
        missing = f" Missing fetch/read citations for: {', '.join(uncited)}." if uncited else ""
        debts.append(
            f"Successful fetch/read_document URLs: {fetches_reads}.{missing} "
            f"Retrieve at least {RESEARCH_PROTOCOL_BENCH_FETCH_FLOOR} distinct URLs successfully, "
            "or retrieve at least one and describe the fetch or read in actions_taken for each of "
            "the first two planned gaps (the first gap alone if only one was planned)."
        )
    return debts
