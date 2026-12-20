"""Recheck delivered research text for forecast leakage."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.backtest.experiments.research_protocol import RESEARCH_PROTOCOL
from metaculus_bot.backtest.live.briefing import (
    _protected_urls,
    _provider_sections,
    _source_references,
    _unprotected_text,
)
from metaculus_bot.backtest.live.leak_gate import LeakGate, confirmed_leaks, workspace_text
from metaculus_bot.backtest.manifest import ManifestQuestion, rebuild_question
from metaculus_bot.backtest.model_call import CallKey, PlannedCall, load_keys, sync_call
from metaculus_bot.backtest.models import BacktestModel, model_by_label
from metaculus_bot.backtest.run_dir import load_rows
from metaculus_bot.backtest.spend import InvocationBudget
from metaculus_bot.constants import (
    RESEARCH_LEAK_AUDIT_CHUNK_CHARS,
    RESEARCH_LEAK_AUDIT_OUTPUT_TOKENS,
    RESEARCH_LEAK_INTERNAL_TOOLS,
)
from metaculus_bot.structured_output_schema import extract_json_block, iter_balanced_braces


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    names = {}
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call.get("function", {})
            if call.get("id") and function.get("name"):
                names[call["id"]] = function["name"]
    return names


def _blocked_tool_ids(arm_dir: Path) -> set[str]:
    path = arm_dir / "tool_events.jsonl"
    if not path.exists():
        return set()
    return {
        event["call_id"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        if (event := json.loads(line)).get("status") == "blocked"
    }


def _briefing_units(run_dir: Path, qid: int) -> list[dict[str, Any]]:
    path = run_dir / "briefings" / str(qid) / "briefing.md"
    if not path.exists():
        return []
    briefing_json = path.parent / "briefing.json"
    details_by_provider = {}
    if briefing_json.exists():
        details_by_provider = {
            str(result["name"]): result.get("details", {})
            for result in json.loads(briefing_json.read_text(encoding="utf-8")).get("provider_results", [])
        }
    units = []
    for index, (provider, section) in enumerate(_provider_sections(path.read_text(encoding="utf-8"))):
        if provider == "prediction_market":
            continue
        units.append(
            {
                "question_id": qid,
                "location": f"{path.relative_to(run_dir).as_posix()}#section-{index}",
                "text": section,
                "kind": "briefing",
                "unit_rule": False,
                "provider": provider,
                "source_references": _source_references(section, details_by_provider.get(provider, {}))
                if provider is not None
                else [],
            }
        )
    return units


def _workspace_units(run_dir: Path, qid: int, directory: Path) -> list[dict[str, Any]]:
    workspace_dir = directory / "workspace"
    if not workspace_dir.exists():
        return []
    briefing_json = directory / "briefing.json"
    state = (
        json.loads(briefing_json.read_text(encoding="utf-8")).get("workspace_state", {})
        if briefing_json.exists()
        else {}
    )
    content_types = state.get("content_types", {})
    units = []
    for path in sorted(item for item in workspace_dir.rglob("*") if item.is_file()):
        text = workspace_text(path, content_types.get("../" + path.relative_to(workspace_dir).as_posix(), ""))
        if text is not None:
            units.append(
                {
                    "question_id": qid,
                    "location": path.relative_to(run_dir).as_posix(),
                    "text": text,
                    "kind": "workspace_text",
                    "unit_rule": True,
                }
            )
    return units


def _arm_messages(run_dir: Path, qid: int) -> Iterator[tuple[Path, list[dict[str, Any]]]]:
    for path in sorted((run_dir / "sessions" / str(qid)).glob("*/messages.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))


def _approved_session_questions(run_dir: Path, question_ids: set[int]) -> set[int]:
    reviewed = {
        qid
        for qid in question_ids
        if (review := run_dir / "briefings" / str(qid) / "redaction_review.json").exists()
        and json.loads(review.read_text(encoding="utf-8")).get("status") == "reviewed"
    }
    return {
        row.question_id
        for row in load_rows(run_dir / "calls.jsonl")
        if row.question_id in reviewed and row.status != "pending" and row.arm in RESEARCH_PROTOCOL.arms
    }


def _llm_units(run_dir: Path, titles: dict[int, str]) -> Iterator[dict[str, Any]]:
    approved_session_questions = _approved_session_questions(run_dir, set(titles))
    for qid in titles:
        briefing = run_dir / "briefings" / str(qid) / "briefing.md"
        if briefing.exists() and qid in approved_session_questions:
            yield {
                "question_id": qid,
                "location": briefing.relative_to(run_dir).as_posix(),
                "text": briefing.read_text(encoding="utf-8"),
            }
        if qid in approved_session_questions:
            yield from _workspace_units(run_dir, qid, run_dir / "briefings" / str(qid))
            for arm_dir in sorted((run_dir / "sessions" / str(qid)).glob("*")):
                yield from _workspace_units(run_dir, qid, arm_dir)
        for path, messages in _arm_messages(run_dir, qid):
            for index, message in enumerate(messages):
                if message.get("role") == "tool" and (text := _message_text(message)).strip():
                    yield {
                        "question_id": qid,
                        "location": f"{path.relative_to(run_dir).as_posix()}#{index}",
                        "text": text,
                    }


def _deterministic_units(run_dir: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    units = []
    for entry in entries:
        qid = int(entry["question_id"])
        units.extend(_briefing_units(run_dir, qid))
        for arm_dir in sorted((run_dir / "sessions" / str(qid)).glob("*")):
            units.extend(_workspace_units(run_dir, qid, arm_dir))
        for messages_path, messages in _arm_messages(run_dir, qid):
            tool_names = _tool_names(messages)
            blocked_tool_ids = _blocked_tool_ids(messages_path.parent)
            for index, message in enumerate(messages):
                role = message.get("role")
                tool_name = message.get("name") or tool_names.get(message.get("tool_call_id", ""))
                if role != "tool" or tool_name in RESEARCH_LEAK_INTERNAL_TOOLS:
                    continue
                if role == "tool" and message.get("tool_call_id") in blocked_tool_ids:
                    continue
                text = _message_text(message)
                if text.strip():
                    units.append(
                        {
                            "question_id": qid,
                            "location": f"{messages_path.relative_to(run_dir).as_posix()}#{index}",
                            "text": text,
                            "kind": "tool_reply",
                            "unit_rule": True,
                        }
                    )
        units.extend(_workspace_units(run_dir, qid, run_dir / "briefings" / str(qid)))
    return units


def _findings_for_unit(gate: LeakGate, unit: dict[str, Any], question: MetaculusQuestion) -> list[dict[str, Any]]:
    text = unit["text"]
    kind = unit["kind"]
    matches = []
    for line in text.splitlines():
        checked = _unprotected_text(line, question) if kind == "briefing" else line
        if rule := gate.line_rule(checked):
            matches.append((rule, line))
    if unit["unit_rule"] and (rule := gate.rule(text)):
        matches = [(rule, text)]
    if kind == "briefing":
        for source in unit["source_references"]:
            if (rule := gate.rule(source)) and not any(source in line for _, line in matches):
                matches.append((rule, source))
                break
    return [
        {
            "question_id": unit["question_id"],
            "location": unit["location"],
            "unit": kind,
            "rule": rule,
            "text": match.strip(),
        }
        for rule, match in matches
    ]


def _llm_chunks(unit: dict[str, Any]) -> Iterator[dict[str, Any]]:
    text = unit["text"]
    for offset in range(0, len(text), RESEARCH_LEAK_AUDIT_CHUNK_CHARS):
        yield {
            **unit,
            "location": f"{unit['location']}#chunk-{offset}",
            "text": text[offset : offset + RESEARCH_LEAK_AUDIT_CHUNK_CHARS],
        }


def _llm_prompt(unit: dict[str, Any], title: str) -> str:
    return (
        "You check research text for one kind of contamination: someone else's forecast of the target question.\n"
        "LEAK: the text reports a forecast of the target question, or of an essentially identical question (same "
        "quantity, same period, same threshold), made by a forecasting platform or its community (Metaculus, Good "
        "Judgment Open, INFER and the like), by a prediction market on that outcome, or by another forecaster, bot or "
        "AI agent forecasting this question (signs: a community prediction or median, a number of forecasters, a "
        "submitted percentile, a market price on this exact outcome).\n"
        "NOT A LEAK: observed data, even from inside the question's period; official statistics; forecasts or "
        "projections that weather services, agencies, central banks, analysts or companies made for their own "
        "purposes; historical base rates; markets or forecasts on a different quantity, period or threshold; a "
        "statement that no forecast was found.\n"
        'Return only a JSON object: {"leaked": true or false, "evidence": "the verbatim forecast and who made it, '
        'or an empty string"}.\n\n'
        f"Target question: {title}\n\nResearch text:\n{unit['text']}"
    )


def _plan(run_dir: Path, titles: dict[int, str]) -> tuple[BacktestModel, list[tuple[PlannedCall, float]]]:
    model = replace(model_by_label("haiku"), reasoning={"effort": "low"}, max_tokens=RESEARCH_LEAK_AUDIT_OUTPUT_TOKENS)
    calls = []
    for item in _llm_units(run_dir, titles):
        for unit in _llm_chunks(item):
            qid = unit["question_id"]
            prompt = _llm_prompt(unit, titles[qid])
            draw = len(calls) + 1
            call = PlannedCall(
                key=CallKey(qid, "live-leak-audit", model.label, draw),
                messages=[{"role": "user", "content": prompt}],
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                session=f"live-leak-audit-{qid}-{draw}",
                extra={"location": unit["location"]},
            )
            estimate = (
                len(prompt.encode()) * model.input_usd_per_m + model.max_tokens * model.output_usd_per_m
            ) / 1_000_000
            calls.append((call, estimate))
    return model, calls


def _inputs(run_dir: Path) -> tuple[list[dict[str, Any]], dict[int, str]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["questions"]
    titles = {
        int(entry["question_id"]): entry.get("question_json", {}).get("question_text") or entry["title"]
        for entry in entries
    }
    return entries, titles


def _source_hits(run_dir: Path, units: list[dict[str, Any]], gates: dict[int, LeakGate]) -> list[dict[str, Any]]:
    provider_source_hits = []
    for unit in units:
        if unit["kind"] != "briefing" or unit["provider"] is None:
            continue
        gate = gates[unit["question_id"]]
        for source in unit["source_references"]:
            if rule := gate.rule(source):
                provider_source_hits.append(
                    {
                        "question_id": unit["question_id"],
                        "provider": unit["provider"],
                        "rule": rule,
                        "source": source,
                    }
                )
                break
    for qid in gates:
        briefing_json = run_dir / "briefings" / str(qid) / "briefing.json"
        if briefing_json.exists():
            saved_hits = json.loads(briefing_json.read_text(encoding="utf-8")).get("provider_source_hits", [])
            provider_source_hits.extend({"question_id": qid, **hit} for hit in saved_hits)
    return provider_source_hits


def audit_run(run_dir: Path) -> dict[str, Any]:
    """Report deterministic matches in text the live sessions received or produced."""
    entries, titles = _inputs(run_dir)
    units = _deterministic_units(run_dir, entries)
    gates = {qid: LeakGate(title) for qid, title in titles.items()}
    questions = {int(entry["question_id"]): rebuild_question(ManifestQuestion(**entry)) for entry in entries}
    for unit in units:
        if unit["kind"] == "briefing":
            protected = _protected_urls(questions[unit["question_id"]])
            unit["source_references"] = [source for source in unit["source_references"] if source not in protected]
    findings = [
        finding
        for unit in units
        for finding in _findings_for_unit(gates[unit["question_id"]], unit, questions[unit["question_id"]])
    ]
    researcher_leads = []
    for qid, gate in gates.items():
        for path, messages in _arm_messages(run_dir, qid):
            for index, message in enumerate(messages):
                if message.get("role") != "assistant":
                    continue
                researcher_leads.extend(
                    {
                        "question_id": qid,
                        "location": f"{path.relative_to(run_dir).as_posix()}#{index}",
                        "rule": rule,
                        "text": line,
                    }
                    for line in _message_text(message).splitlines()
                    if (rule := gate.line_rule(line))
                )
    provider_source_hits = _source_hits(run_dir, units, gates)
    confirmed = confirmed_leaks(run_dir, set(titles))
    _, calls = _plan(run_dir, titles)
    finding_qids = {finding["question_id"] for finding in findings}
    return {
        "run_dir": str(run_dir),
        "scanned_units": len(units),
        "deterministic_findings": findings,
        "provider_source_hits": provider_source_hits,
        "researcher_leads": researcher_leads,
        "confirmed_leak_question_ids": sorted(set(confirmed)),
        "llm_pass_estimate_usd": sum(cost for _, cost in calls),
        "llm_pass_estimated_calls": len(calls),
        "summary": {
            "deterministic_findings": len(findings),
            "questions_with_deterministic_hits": len(finding_qids),
            "provider_source_questions": len({hit["question_id"] for hit in provider_source_hits}),
            "confirmed_leak_questions": len(set(confirmed)),
        },
    }


def _decision(text: str) -> dict[str, Any]:
    """The reviewer's JSON object, fenced or bare."""
    raw = extract_json_block(text) or next(iter_balanced_braces(text), None)
    if raw is None:
        raise ValueError(f"LLM audit reply holds no JSON object: {text[:300]!r}")
    return json.loads(raw)


async def run_llm_audit(run_dir: Path, budget_usd: float) -> dict[str, Any]:
    """Run a priced Haiku low-effort review over every delivered text unit."""
    if not math.isfinite(budget_usd) or budget_usd <= 0:
        raise ValueError("LLM audit budget must be a positive finite number")
    _, titles = _inputs(run_dir)
    model, planned = _plan(run_dir, titles)
    upper_bound_usd = sum(cost for _, cost in planned)
    if upper_bound_usd > budget_usd:
        raise ValueError(f"LLM audit upper-bound estimate ${upper_bound_usd:.4f} exceeds budget ${budget_usd:.4f}")
    if not planned:
        return {"findings": [], "calls": 0, "spent_usd": 0.0, "upper_bound_usd": 0.0, "audited_units": []}
    keys = load_keys([model])
    budget = InvocationBudget(budget_usd)
    findings = []
    for call, estimate in planned:
        if not budget.can_afford(estimate):
            raise ValueError("LLM audit reached its budget before completing every delivered unit")
        response = await sync_call(model, keys, call)
        if response.pricing_error:
            raise ValueError(response.pricing_error)
        budget.add_reply(response.reply)
        if response.reply.charged_usd is None:
            raise ValueError("LLM audit response has no reported charge")
        decision = _decision(response.reply.text)
        if type(decision.get("leaked")) is not bool or not isinstance(decision.get("evidence"), str):
            raise ValueError("LLM audit returned an invalid decision object")
        if decision["leaked"]:
            findings.append(
                {
                    "question_id": call.key.question_id,
                    "location": call.extra["location"],
                    "evidence": decision["evidence"],
                }
            )
    return {
        "findings": findings,
        "audited_units": [
            {"location": call.extra["location"], "prompt": call.messages[0]["content"]} for call, _ in planned
        ],
        "calls": len(planned),
        "spent_usd": budget.spent_usd,
        "upper_bound_usd": upper_bound_usd,
    }


def unaudited_locations(run_dir: Path, audited_units: list[dict[str, str]]) -> list[str]:
    """Find current audit units whose exact review prompt was not covered."""
    _, titles = _inputs(run_dir)
    _, planned = _plan(run_dir, titles)
    covered = {(unit["location"], unit["prompt"]) for unit in audited_units}
    return [
        call.extra["location"]
        for call, _ in planned
        if (call.extra["location"], call.messages[0]["content"]) not in covered
    ]
