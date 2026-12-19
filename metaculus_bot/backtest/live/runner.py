"""Run prospective research pairs with a shared briefing and independent sessions."""

import asyncio
import json
import logging
import math
import random
import time
from collections import Counter
from collections.abc import Coroutine, Sequence
from contextvars import ContextVar
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from metaculus_bot.backtest.experiments.research_protocol import BRIEFING_ARM
from metaculus_bot.backtest.live.archive import build_archive
from metaculus_bot.backtest.live.briefing import BriefingSnapshot, load_snapshot
from metaculus_bot.backtest.live.estimate import estimate_live
from metaculus_bot.backtest.live.manifest import live_question
from metaculus_bot.backtest.live.session import LiveDeps, LiveOptions, run_session
from metaculus_bot.backtest.live.trace import QuestionSpend, install_key_tracker, question_spend
from metaculus_bot.backtest.manifest import Manifest, ManifestQuestion, load_manifest
from metaculus_bot.backtest.models import model_by_label
from metaculus_bot.backtest.reply_scoring import STATUS_BRIEFING_DONE, STATUS_SESSION_FAILED
from metaculus_bot.backtest.run_dir import (
    CallRow,
    RunLock,
    append_row,
    load_rows,
    read_run_meta,
    run_logging,
    write_run_meta,
)
from metaculus_bot.backtest.spend import build_parser_llm
from metaculus_bot.config import load_environment
from metaculus_bot.constants import RESEARCH_PROTOCOL_BENCH_ORDER_SEED, STATUS_MARKET_EXCLUDED
from metaculus_bot.credit_telemetry import install_role_spend_tracker, owner_spend_usd
from metaculus_bot.fallback_openrouter import get_generic_key_fallback_count
from metaculus_bot.research.agentic import build_gap_fill_tools
from metaculus_bot.research.agentic.driver_prompt import SupportedQuestion
from metaculus_bot.research.agentic.llm import build_default_llm_call
from metaculus_bot.research.production_flags import apply_production_research_flags

logger = logging.getLogger(__name__)
_fallback_owner: ContextVar[tuple[int, str]] = ContextVar("bench_fallback_owner")


class _FallbackHandler(logging.Handler):
    """Attribute counter increments at the synchronous warning before the next task can run."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.initial = self.previous = get_generic_key_fallback_count()
        self.counts: Counter[tuple[int, str]] = Counter()

    def emit(self, record: logging.LogRecord) -> None:
        current = get_generic_key_fallback_count()
        if current != self.previous:
            self.counts[_fallback_owner.get()] += current - self.previous
            self.previous = current


def _production() -> LiveDeps:
    load_environment()
    apply_production_research_flags()
    return LiveDeps(build_gap_fill_tools, build_default_llm_call, build_parser_llm, time.monotonic)


def redact_live(directory: Path, question_ids: Sequence[int] | None = None) -> dict[int, int]:
    with RunLock(directory):
        manifest = load_manifest(directory / "manifest.json")
        entries = {entry.question_id: entry for entry in manifest.questions}
        ids = list(entries) if question_ids is None else list(question_ids)
        if set(ids) - entries.keys():
            raise ValueError("Selected question absent from manifest")
        counts = {}
        for qid in ids:
            target = directory / "briefings" / str(qid)
            review = target / "redaction_review.json"
            if (target / "briefing.json").exists() or review.exists():
                raise FileExistsError(f"Refusing to overwrite briefing or review for {qid}")
            question = cast(SupportedQuestion, live_question(entries[qid]))
            snapshot = build_archive(question, target, Path(manifest.archive_dir))
            snapshot.workspace_dir.mkdir(parents=True, exist_ok=True)
            (target / "images").mkdir(exist_ok=True)
            data = asdict(snapshot)
            del data["workspace_dir"]
            research = data.pop("research")
            (target / "review_input.md").write_text(research)
            (target / "briefing.md").write_text(research)
            (target / "briefing.json").write_text(json.dumps(data, indent=2))
            review.write_text(json.dumps({"status": "pending", "review_input": research}, indent=2))
            counts[qid] = snapshot.briefing_leak_count
        return counts


def _reviewed_snapshot(directory: Path, qid: int, *, resumed: bool = False) -> BriefingSnapshot:
    path = directory / "redaction_review.json"
    if not path.exists():
        raise ValueError(f"Missing redaction review for {qid}. Run live-redact first.")
    review = json.loads(path.read_text())
    if review.get("status") != "reviewed":
        raise ValueError(f"Redaction review for {qid} must be reviewed before spending")
    removals = review.get("remove_lines")
    if not (
        isinstance(review.get("reviewer"), str)
        and review["reviewer"].strip()
        and isinstance(review.get("notes"), str)
        and isinstance(removals, list)
        and all(isinstance(line, str) for line in removals)
    ):
        raise ValueError(f"Invalid redaction review for {qid} in {path}")
    snapshot = load_snapshot(directory)
    if snapshot.question_id != qid or snapshot.gathered_date is None:
        raise ValueError(f"Expected archived briefing for {qid}")
    original = directory / "review_input.md"
    if not original.exists():
        raise ValueError(f"Missing original review input for {qid}")
    text = original.read_bytes().decode("utf-8")
    if review.get("review_input") != text:
        raise ValueError(f"Review input changed for {qid}")
    lines = text.split("\n")
    normalized = [line.removesuffix("\r") for line in lines]
    for line in removals:
        if line not in normalized:
            raise ValueError(f"Question {qid} has no match for {line!r}")
    filtered = "\n".join(
        line for line, normalized_line in zip(lines, normalized, strict=True) if normalized_line not in removals
    )
    allowed = (filtered,) if resumed else (text, filtered)
    if snapshot.research not in allowed:
        raise ValueError(f"Reviewed briefing changed for {qid}")
    return replace(snapshot, research=filtered)


def _prepare(directory: Path, manifest: Manifest, options: LiveOptions, rows: list[CallRow]) -> dict[str, Any]:
    meta = read_run_meta(directory)
    excluded_tools = sorted(set(options.excluded_tools))
    if (rows or "max_usd_per_question" in meta) and meta.get("max_usd_per_question") != options.max_usd_per_question:
        raise ValueError("Cannot change max_usd_per_question on resume")
    if rows and (meta["effort"] != options.effort or meta["experiment"] != options.experiment.name):
        raise ValueError("Cannot change effort or experiment after spending")
    if rows and meta["model"]["label"] != options.experiment.model_label:
        raise ValueError("Cannot change model after spending")
    if rows and meta.get("excluded_tools", []) != excluded_tools:
        raise ValueError("Cannot change excluded tools after spending")
    if "question_order" not in meta:
        order = [entry.question_id for entry in manifest.questions]
        random.Random(RESEARCH_PROTOCOL_BENCH_ORDER_SEED).shuffle(order)  # noqa: S311 - reproducible question order
        meta["question_order"] = order
    if set(meta["question_order"]) != {entry.question_id for entry in manifest.questions}:
        raise ValueError("Manifest question IDs changed")
    model = asdict(model_by_label(options.experiment.model_label))
    model["reasoning"] = {"effort": options.effort}
    if rows and meta["model"]["slug"] != model["slug"]:
        raise ValueError("Cannot change model configuration after spending")
    meta.update(
        label=directory.name,
        experiment=options.experiment.name,
        effort=options.effort,
        model=model,
        excluded_tools=excluded_tools,
        max_usd_per_question=options.max_usd_per_question,
    )
    write_run_meta(directory, meta)
    return meta


async def _together(*coroutines: Coroutine[Any, Any, None]) -> None:
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class _Run:
    def __init__(self, directory: Path, options: LiveOptions, deps: LiveDeps):
        self.directory = directory
        self.path = directory / "calls.jsonl"
        self.options = options
        self.deps = deps
        cap = options.max_usd_per_question
        if cap is None or not math.isfinite(cap) or cap <= 0:
            raise ValueError("max_usd_per_question must be finite and positive")
        if not math.isfinite(options.budget_usd) or options.budget_usd <= 0:
            raise ValueError("budget_usd must be finite and positive")
        self.cap = cap
        self.active: dict[int, QuestionSpend] = {}
        self.spent_usd = 0.0
        self.limit = asyncio.Semaphore(options.question_concurrency)
        self.funds = asyncio.Condition()
        self.stopped = False
        self.fallbacks = _FallbackHandler()
        self.reviewed: dict[int, BriefingSnapshot] = {}
        self.saved = {(row.question_id, row.arm): row for row in load_rows(self.path)}

    def can_admit(self) -> bool:
        reserved = sum(max(self.cap, spend.current) for spend in self.active.values())
        return self.spent_usd + reserved + self.cap <= self.options.budget_usd

    async def question(self, entry: ManifestQuestion) -> None:
        qid = entry.question_id
        async with self.limit:
            async with self.funds:
                await self.funds.wait_for(lambda: not self.active or self.can_admit())
                if not self.can_admit():
                    if not self.stopped:
                        logger.warning("Budget stop before question %s after $%.4f spent", qid, self.spent_usd)
                    self.stopped = True
                    return
                arms = self.options.experiment.arms
                previous = sum(self.saved[qid, arm].cost_usd or 0.0 for arm in arms if (qid, arm) in self.saved)
                owners = [f"{qid}:{arm}" for arm in arms]
                spend = QuestionSpend(self.cap, previous, {owner: owner_spend_usd(owner) for owner in owners})
                self.active[qid] = spend
            token = question_spend.set(spend)
            try:
                await self.pair(entry)
            finally:
                question_spend.reset(token)
            async with self.funds:
                self.spent_usd += spend.current
                del self.active[qid]
                self.funds.notify_all()

    async def pair(self, entry: ManifestQuestion) -> None:
        qid = entry.question_id
        question = cast(SupportedQuestion, live_question(entry))
        directory = self.directory / "briefings" / str(qid)
        _fallback_owner.set((qid, BRIEFING_ARM))
        snapshot = self.reviewed[qid]
        if (qid, BRIEFING_ARM) not in self.saved:
            pending = directory / "briefing.md.tmp"
            pending.write_text(snapshot.research)
            pending.replace(directory / "briefing.md")
            row = CallRow(
                qid,
                entry.qtype,
                BRIEFING_ARM,
                self.options.experiment.model_label,
                1,
                STATUS_BRIEFING_DONE,
                "",
                started_utc=snapshot.started_utc,
                finished_utc=snapshot.finished_utc,
                cost_usd=snapshot.spend_usd,
                extra={
                    **snapshot.flags(),
                    "unpriced_calls": snapshot.unpriced_calls,
                    "personal_key_fallbacks": self.fallbacks.counts[qid, BRIEFING_ARM],
                },
            )
            append_row(self.path, row)
            self.saved[qid, BRIEFING_ARM] = row
        if snapshot.market_flags:
            markets = "; ".join(
                str(market.get("market") or market.get("title") or market) for market in snapshot.market_flags
            )
            excluded = CallRow(
                qid,
                entry.qtype,
                "excluded",
                self.options.experiment.model_label,
                1,
                STATUS_MARKET_EXCLUDED,
                "",
                started_utc=snapshot.started_utc,
                finished_utc=snapshot.finished_utc,
                error=f"Market eligibility screen found same-quantity market(s): {markets}",
                extra={**snapshot.flags(), "reason": "same_quantity_market"},
            )
            append_row(self.path, excluded)
            self.saved[qid, excluded.arm] = excluded
            return
        arms = self.options.experiment.arms
        starts = {arm: self.saved[qid, arm].started_utc for arm in arms if (qid, arm) in self.saved}
        previous = tuple(starts)

        async def session(arm: str) -> None:
            starts[arm] = datetime.now(UTC).isoformat()
            _fallback_owner.set((qid, arm))
            result = await run_session(
                question,
                snapshot,
                arm,
                deps=self.deps,
                options=self.options,
                directory=self.directory / "sessions" / str(qid) / arm,
            )
            final = result.final_row
            final.extra.update(
                resumed=bool(previous), pair_start_times=starts, personal_key_fallbacks=self.fallbacks.counts[qid, arm]
            )
            append_row(self.path, result.pre_row)
            append_row(self.path, final)
            self.saved[qid, arm] = final

        await _together(*(session(arm) for arm in arms if arm not in starts))
        for arm in previous:
            final = self.saved[qid, arm]
            final.extra.update(resumed=bool(previous), pair_start_times=starts)
            append_row(self.path, final)


async def run_live(run_dir: Path, options: LiveOptions, *, deps: LiveDeps | None = None) -> int:
    if options.question_concurrency < 1:
        raise ValueError("Question concurrency must be positive")
    with RunLock(run_dir), run_logging(run_dir):
        manifest = load_manifest(run_dir / "manifest.json")
        install_role_spend_tracker()
        install_key_tracker()
        run = _Run(run_dir, options, deps or _production())
        rows = list(run.saved.values())
        meta = _prepare(run_dir, manifest, options, rows)
        estimates = estimate_live(manifest, rows, options, calibrate_from=None)["remaining_usd_by_question"]
        entries = {entry.question_id: entry for entry in manifest.questions}
        order = [qid for qid in meta["question_order"] if qid in estimates]
        if any(entries[qid].api_resolution_string is not None for qid in order):
            raise ValueError("Cannot research a resolved question")
        run.reviewed = {
            qid: _reviewed_snapshot(run_dir / "briefings" / str(qid), qid, resumed=(qid, BRIEFING_ARM) in run.saved)
            for qid in order
        }
        fallback_logger = logging.getLogger("metaculus_bot.fallback_openrouter")
        handler = run.fallbacks
        fallback_logger.addHandler(handler)
        try:
            await _together(*(run.question(entries[qid]) for qid in order))
        finally:
            fallback_logger.removeHandler(handler)
        fallbacks = get_generic_key_fallback_count() - handler.initial
        by_question = {
            qid: sum(handler.counts[qid, arm] for arm in (BRIEFING_ARM, *options.experiment.arms)) for qid in order
        }
        if sum(by_question.values()) != fallbacks:
            raise RuntimeError(f"Unattributed personal key fallbacks: {fallbacks=}, {by_question=}")
        counts = Counter(row.status for row in run.saved.values() if row.arm in options.experiment.arms)
        excluded_markets = sum(row.status == STATUS_MARKET_EXCLUDED for row in run.saved.values())
        meta["summary"] = {
            **counts,
            STATUS_SESSION_FAILED: counts[STATUS_SESSION_FAILED],
            STATUS_MARKET_EXCLUDED: excluded_markets,
            "spent_usd": run.spent_usd,
            "personal_key_fallbacks": fallbacks,
            "personal_key_fallbacks_by_question": by_question,
            "budget_stopped": run.stopped,
        }
        write_run_meta(run_dir, meta)
        logger.info("Live session summary %s", meta["summary"])
        if fallbacks:
            logger.error(
                "Live run finished with %d personal-key fallbacks across %d questions. Exiting non-zero.",
                fallbacks,
                sum(bool(n) for n in by_question.values()),
            )
        return int(run.stopped or fallbacks > 0)
