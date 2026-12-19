"""Research orchestration extracted from TemplateForecaster.

Encapsulates provider selection, caching, the
diagnostics seam, and the per-question time budget. The TemplateForecaster delegates
run_research to an instance of this class.

The stages that are self-contained live in sibling modules as plain functions, called
from here. The two that produce accounting RETURN it (a soft-fail reason, a
``GapFillOutcome``) and this class owns the counters, which is what keeps the counters
in one place while the stages stay callable without an orchestrator:

* ``provider_fanout`` — running the selected providers under the research-phase deadline.
* ``section_format`` — provider headers and heading levels in the assembled bundle.
* ``asknews_summarization`` — the AskNews-only summarizer pass (it's the one provider
  that returns raw article text rather than LLM-written prose; all others pass through).
* ``gap_fill_stages`` — the two optional gap-fill passes and their budget accounting.
* ``degradation_views`` — read-only views onto the research side's module counters,
  re-exposed below as orchestrator attributes for the consumers that read them there.
"""

import asyncio
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from forecasting_tools import GeneralLlm
from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    DEFAULT_MAX_CONCURRENT_RESEARCH,
    FINANCIAL_DATA_ENABLED_ENV,
    GAP_FILL_V2_ENABLED_ENV,
    GEMINI_SEARCH_ENABLED_ENV,
    GEMINI_SEARCH_MODEL_ENV,
    NATIVE_SEARCH_ENABLED_ENV,
    NATIVE_SEARCH_MODEL_ENV,
    PREDICTION_MARKETS_ENABLED_ENV,
    RESOLUTION_SOURCE_ENABLED_ENV,
    TS_ANCHOR_ENABLED_ENV,
    env_flag_enabled,
)
from metaculus_bot.fallback_openrouter import _record_deprecation_if_matched
from metaculus_bot.llm_retry import llm_error_fields
from metaculus_bot.prompts import outside_venue_market_odds_scope
from metaculus_bot.research import (
    degradation_views,
    financial_data,
    gemini_search,
    prediction_market,
    resolution_source,
    timeseries_anchor,
)
from metaculus_bot.research.agentic.types import ResearchLoopResult
from metaculus_bot.research.asknews_summarization import summarize_asknews
from metaculus_bot.research.gap_fill_stages import run_gap_fill_passes
from metaculus_bot.research.provider_diagnostics import (
    SUCCEEDED_STATUSES,
    ProviderResult,
    format_provider_diagnostics_block,
    pop_provider_detail,
)
from metaculus_bot.research.provider_fanout import _empty_provider, await_providers_within_deadline
from metaculus_bot.research.providers import (
    ResearchCallable,
    choose_provider_with_name,
    is_asknews_subscription_error,
    native_search_provider,
)
from metaculus_bot.research.section_format import _demote_inner_headings, assemble_provider_sections
from metaculus_bot.research.workspace import new_workspace
from metaculus_bot.research.workspace import workspace as workspace_context
from metaculus_bot.run_status import RUN_STATUS
from metaculus_bot.time_budget import QuestionTimeBudget

# Re-export for out-of-package callers. See docs/research.md "Orchestrator implementation notes".
__all__ = ["Briefing", "ResearchOrchestrator", "_demote_inner_headings"]

_PROVIDER_ERROR_MESSAGE_MAX_CHARS = 300

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Briefing:
    research: str
    provider_results: list[ProviderResult]
    asknews_raw: Any
    resolution_source_urls: list[str]
    resolution_image_urls: list[str]


class ResearchOrchestrator:
    """Manages research provider selection, parallel execution, caching, and gap-fill."""

    def __init__(
        self,
        *,
        default_llm: GeneralLlm,
        summarizer_llm: GeneralLlm,
        custom_provider: ResearchCallable | None = None,
        research_cache: dict[int, str] | None = None,
        is_benchmarking: bool = False,
        suppress_outside_venue_market_odds: bool = False,
        max_concurrent_research: int = DEFAULT_MAX_CONCURRENT_RESEARCH,
        research_sink: Callable[..., None] | None = None,
    ) -> None:
        self._summarizer_llm = summarizer_llm
        self._custom_provider = custom_provider
        self._research_cache = research_cache
        self._is_benchmarking = is_benchmarking
        self.suppress_outside_venue_market_odds = suppress_outside_venue_market_odds
        self._concurrency_limiter = asyncio.Semaphore(max_concurrent_research)
        self._research_sink = research_sink
        # Withheld from the forecaster-facing text. See docs/research.md "Orchestrator implementation notes".
        self._comment_diagnostics: dict[int, str] = {}
        # Any exception, not just timeouts. See docs/research.md "Orchestrator implementation notes".
        self.provider_failure_count: int = 0
        # Alertable: ships raw articles as the briefing. See docs/research.md "Orchestrator implementation notes".
        self.summarizer_failure_count: int = 0
        # Genuine v2 crashes only, and alertable. See docs/research.md "Orchestrator implementation notes".
        self.gap_fill_v2_error_count: int = 0
        # Off-fast-path budget thinning, deduped. See docs/research.md "Orchestrator implementation notes".
        self.research_budget_cut_count: int = 0
        self._research_budget_cut_seen: set[object] = set()

    def _record_research_budget_cut(self, question: MetaculusQuestion, *, fast_path: bool) -> None:
        """Count one question's budget-driven research degradation, once, off the fast path."""
        if fast_path:
            return
        key: object = getattr(question, "id_of_question", None) or id(question)
        if key in self._research_budget_cut_seen:
            return
        self._research_budget_cut_seen.add(key)
        self.research_budget_cut_count += 1

    async def run_research(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None = None,
    ) -> str:
        research, result = await self.run_research_with_loop(question, time_budget)
        if result is not None and result.continuation_context is not None:
            await result.continuation_context.cleanup()
        return research

    async def run_research_with_loop(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None = None,
    ) -> tuple[str, ResearchLoopResult | None]:
        """Build one question's research bundle, inside its time budget if it has one.

        ``time_budget`` is None for every caller that isn't the per-question
        pipeline (tests, the research-only tooling), and then the phase runs
        unbounded exactly as it did before. When present it does two things: on a
        thin window (``fast_path``) the OPTIONAL stages are not run at all, and in
        every case the phase is bounded by its share of the remaining budget so it
        cannot spend the time the forecast fan-out and the prediction POST need.
        """
        cache_key, cached = self._lookup_research_cache(question)
        if cached is not None:
            logger.info(f"Using cached research for question {cache_key}")
            return cached, None

        async with self._concurrency_limiter:
            cache_key, cached = self._lookup_research_cache(question)
            if cached is not None:
                logger.info(f"Using cached research for question {cache_key} (double-check)")
                return cached, None

            fast_path = time_budget is not None and time_budget.fast_path
            if fast_path or self._is_benchmarking or not env_flag_enabled(GAP_FILL_V2_ENABLED_ENV):
                return await self._gather_research(question, time_budget, cache_key, fast_path=fast_path)
            directory, workspace = new_workspace()
            token = workspace_context.set(workspace)
            transferred = False
            try:
                research, v2_result = await self._gather_research(question, time_budget, cache_key, fast_path=fast_path)
                if v2_result is not None and v2_result.continuation_context is not None:
                    v2_result.continuation_context.take_workspace(workspace, directory)
                    transferred = True
                return research, v2_result
            finally:
                workspace_context.reset(token)
                if not transferred:
                    try:
                        await workspace.aclose()
                    finally:
                        directory.cleanup()

    async def _gather_research(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None,
        cache_key: int | None,
        *,
        fast_path: bool,
    ) -> tuple[str, ResearchLoopResult | None]:
        briefing = await self.gather_briefing(question, time_budget, fast_path=fast_path)
        provider_names = [provider_result.name for provider_result in briefing.provider_results]

        research, gap_fill_v2_payload, v2_result = await self._run_gap_fill_passes(
            question,
            briefing.research,
            fast_path=fast_path,
            time_budget=time_budget,
            resolution_source_urls=briefing.resolution_source_urls,
            resolution_image_urls=briefing.resolution_image_urls,
        )

        # Deliberately kept out of the returned research. See docs/research.md "Orchestrator implementation notes".
        diagnostics_block = format_provider_diagnostics_block(briefing.provider_results)
        qid = getattr(question, "id_of_question", None)
        if diagnostics_block:
            logger.info(f"Provider diagnostics for URL {question.page_url}:\n{diagnostics_block}")
            if qid is not None:
                self._comment_diagnostics[qid] = diagnostics_block

        self._store_research_cache(cache_key, research)
        logger.info(f"Found Research for URL {question.page_url}:\n{research}")

        if self._research_sink is not None and qid is not None:
            try:
                # providers_used is legacy. See docs/research.md "Orchestrator implementation notes".
                self._research_sink(
                    qid=qid,
                    post_id=getattr(question, "id_of_post", None),
                    page_url=question.page_url,
                    question_text=question.question_text,
                    research_text=research,
                    providers_used=provider_names,
                    gap_fill_used=False,
                    provider_results=[asdict(r) for r in briefing.provider_results],
                    providers_attempted=provider_names,
                    providers_succeeded=[
                        result.name for result in briefing.provider_results if result.status in SUCCEEDED_STATUSES
                    ],
                    gap_fill_v2=gap_fill_v2_payload,
                    provider_diagnostics_block=diagnostics_block,
                    asknews_raw=briefing.asknews_raw,
                )
            except (
                Exception
            ):  # HARNESS-SCAN-EXEMPT-broad-except — archive write is best-effort; never blocks the forecast
                logger.exception("Research sink failed for qid=%d; continuing", qid)

        return research, v2_result

    async def gather_briefing(
        self,
        question: MetaculusQuestion,
        time_budget: QuestionTimeBudget | None = None,
        *,
        fast_path: bool = False,
    ) -> Briefing:
        providers = self._select_research_providers(fast_path=fast_path)
        provider_names = [name for _, name in providers]
        logger.info(f"Using research providers: {provider_names}")

        research, provider_results, asknews_raw = await self._run_providers_parallel(
            question, providers, time_budget=time_budget
        )
        for provider_result in provider_results:
            RUN_STATUS.record_provider_result(
                name=provider_result.name,
                status=provider_result.status,
                error_type=provider_result.error_type,
                details=provider_result.details,
            )
        if any(result.status == "deadline" for result in provider_results):
            # Off the fast path nothing else counts this. See docs/research.md "Orchestrator implementation notes".
            self._record_research_budget_cut(question, fast_path=fast_path)

        resolution_sources = next(
            (result.details for result in provider_results if result.name == "resolution_source"),
            {},
        )
        return Briefing(
            research=research,
            provider_results=provider_results,
            asknews_raw=asknews_raw,
            resolution_source_urls=resolution_sources.get("fetched_urls", []),
            resolution_image_urls=resolution_sources.get("image_urls", []),
        )

    def pop_provider_diagnostics(self, qid: int | None) -> str:
        """Return-and-clear the comment-bound provider-diagnostics block for a question.

        The other half of the diagnostics seam in ``run_research``: the block is
        withheld from the forecaster-facing research text, and the forecaster pops
        it here when assembling ``research_report`` (the published comment).
        Popping keeps the stash from growing across a batch. Returns ``""`` when
        no diagnostics were recorded for the qid.
        """
        if qid is None:
            return ""
        return self._comment_diagnostics.pop(qid, "")

    def _lookup_research_cache(self, question: MetaculusQuestion) -> tuple[int | None, str | None]:
        cache_key = getattr(question, "id_of_question", None)
        if not self._is_benchmarking or self._research_cache is None or cache_key is None:
            return cache_key, None
        return cache_key, self._research_cache.get(cache_key)

    def _store_research_cache(self, cache_key: int | None, research: str) -> None:
        if not self._is_benchmarking or self._research_cache is None or cache_key is None:
            return
        self._research_cache[cache_key] = research
        logger.info(f"Cached research for question {cache_key}")

    def _select_research_provider(self) -> tuple[ResearchCallable, str]:
        if self._custom_provider is not None:
            return self._custom_provider, "custom"

        return choose_provider_with_name()

    def _select_research_providers(self, fast_path: bool = False) -> list[tuple[ResearchCallable, str]]:
        """Assemble the enabled providers for one question.

        ``fast_path`` is the time-budget thin-window mode: drop the two SLOW search
        providers (native_search, gemini_search) and keep everything else. The cheap
        hard-capped providers stay, because they run CONCURRENTLY with the primary and
        so cannot shorten the phase; ``resolution_source`` is handed the flag instead, so
        its two expensive escalation rungs decline while its cheap rungs run. Anything
        still straggling past the research window is cancelled by
        ``await_providers_within_deadline`` with its partial bundle kept. The measured
        provenance for what the fast path sheds is in docs/research.md "Orchestrator
        implementation notes".
        """
        providers: list[tuple[ResearchCallable, str]] = []

        primary, primary_name = self._select_research_provider()
        if primary_name != "none":
            providers.append((primary, primary_name))

        if not fast_path and env_flag_enabled(NATIVE_SEARCH_ENABLED_ENV):
            model = os.getenv(NATIVE_SEARCH_MODEL_ENV)
            providers.append(
                (
                    native_search_provider(model, is_benchmarking=self._is_benchmarking),
                    "native_search",
                )
            )

        if not fast_path and env_flag_enabled(GEMINI_SEARCH_ENABLED_ENV):
            gemini_model = os.getenv(GEMINI_SEARCH_MODEL_ENV)
            providers.append(
                (
                    gemini_search.gemini_search_provider(gemini_model, is_benchmarking=self._is_benchmarking),
                    "gemini_search",
                )
            )

        if env_flag_enabled(FINANCIAL_DATA_ENABLED_ENV):
            providers.append(
                (financial_data.financial_data_provider(is_benchmarking=self._is_benchmarking), "financial_data")
            )

        if env_flag_enabled(TS_ANCHOR_ENABLED_ENV):
            providers.append(
                (
                    timeseries_anchor.timeseries_anchor_provider(is_benchmarking=self._is_benchmarking),
                    "timeseries_anchor",
                )
            )

        if env_flag_enabled(PREDICTION_MARKETS_ENABLED_ENV):
            providers.append(
                (
                    prediction_market.prediction_market_provider(is_benchmarking=self._is_benchmarking),
                    "prediction_market",
                )
            )

        if env_flag_enabled(RESOLUTION_SOURCE_ENABLED_ENV):
            # Stays on the fast path; the flag makes only its two expensive rungs decline.
            providers.append(
                (
                    resolution_source.resolution_source_provider(
                        is_benchmarking=self._is_benchmarking, fast_path=fast_path
                    ),
                    "resolution_source",
                )
            )

        if not providers:
            providers.append((_empty_provider, "none"))

        return providers

    def _failed_provider_result(self, name: str, exc: Exception, latency_ms: int, qid: int | None) -> ProviderResult:
        """Classify a provider that raised: ``inactive`` for expected off-season AskNews, else ``errored``.

        Only ``errored`` bumps ``provider_failure_count`` (which reddens CI) and
        feeds the deprecation matcher; an inactive subscription is a known
        off-season state, not degradation.
        """
        if name == "asknews" and is_asknews_subscription_error(exc):
            status = "inactive"
            logger.info(
                "Research provider %s inactive (expected off-season): %s: %s",
                name,
                type(exc).__name__,
                exc,
            )
        else:
            status = "errored"
            self.provider_failure_count += 1
            logger.warning(
                f"RESEARCH_PROVIDER_FAILED: question={qid} provider={name} {llm_error_fields(exc)} detail={exc}"
            )
            _record_deprecation_if_matched(f"<provider:{name}>", str(exc))
        return ProviderResult(
            name=name,
            status=status,
            chars=0,
            latency_ms=latency_ms,
            error_type=type(exc).__name__,
            error_message=str(exc)[:_PROVIDER_ERROR_MESSAGE_MAX_CHARS],
        )

    async def _run_providers_parallel(
        self,
        question: MetaculusQuestion,
        providers: list[tuple[ResearchCallable, str]],
        time_budget: QuestionTimeBudget | None = None,
    ) -> tuple[str, list[ProviderResult], str]:
        """Run the selected providers concurrently and assemble their sections.

        Returns the assembled bundle, one ``ProviderResult`` per provider, and the raw
        pre-summarization AskNews articles for the archive (``""`` when AskNews did not
        run or errored). See docs/research.md
        "Orchestrator implementation notes" for why that raw text is captured.
        """
        asknews_raw_holder: dict[str, str] = {}

        async def _run_one(provider: ResearchCallable, name: str) -> tuple[str, ProviderResult]:
            started = time.monotonic()
            # Needed to drain the per-source registry. See docs/research.md "Orchestrator implementation notes".
            qid = getattr(question, "id_of_question", None)
            try:
                raw = await provider(question)
                # AskNews alone returns raw markdown. See docs/research.md "Orchestrator implementation notes".
                if name == "asknews" and raw and raw.strip():
                    # Empty raw must skip the summarizer. See docs/research.md "Orchestrator implementation notes".
                    asknews_raw_holder["text"] = raw
                    raw = await self._summarize_asknews(question, raw)
                latency_ms = int((time.monotonic() - started) * 1000)
                has_output = bool(raw and raw.strip())
                status = "ok" if has_output else "empty"
                result = ProviderResult(
                    name=name,
                    status=status,
                    chars=len(raw) if has_output else 0,
                    latency_ms=latency_ms,
                    details=pop_provider_detail(qid, name),
                )
                return (raw, result)
            except asyncio.CancelledError:
                # BaseException skips the drain below. See docs/research.md "Orchestrator implementation notes".
                pop_provider_detail(qid, name)
                raise
            except Exception as e:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except — isolate provider failures so sibling research and forecasting continue
                # No stale entry may leak into a later call. See docs/research.md "Orchestrator implementation notes".
                pop_provider_detail(qid, name)
                latency_ms = int((time.monotonic() - started) * 1000)
                return ("", self._failed_provider_result(name, e, latency_ms, qid))

        with outside_venue_market_odds_scope(self.suppress_outside_venue_market_odds):
            results = await await_providers_within_deadline(providers, _run_one, time_budget)
        combined, provider_results = assemble_provider_sections(results)
        return combined, provider_results, asknews_raw_holder.get("text", "")

    async def _summarize_asknews(self, question: MetaculusQuestion, research: str) -> str:
        """Summarize raw AskNews articles, counting a soft-fail on the way through.

        ``summarize_asknews`` reports the degradation instead of counting it, so the
        ``summarizer_failure_count`` the end-of-run degradation line reads is bumped
        here. Kept as a method because it is the suite's class-level patch surface.
        """
        text, soft_fail_reason = await summarize_asknews(question, research, summarizer_llm=self._summarizer_llm)
        if soft_fail_reason is not None:
            self.summarizer_failure_count += 1
        return text

    async def _run_gap_fill_passes(
        self,
        question: MetaculusQuestion,
        research: str,
        *,
        fast_path: bool,
        time_budget: QuestionTimeBudget | None,
        resolution_image_urls: list[str] | None = None,
        resolution_source_urls: list[str] | None = None,
    ) -> tuple[str, dict | None, ResearchLoopResult | None]:
        """Run agentic research and record failures and budget cuts."""
        outcome = await run_gap_fill_passes(
            question,
            research,
            fast_path=fast_path,
            is_benchmarking=self._is_benchmarking,
            time_budget=time_budget,
            resolution_image_urls=resolution_image_urls,
            resolution_source_urls=resolution_source_urls,
        )
        self.gap_fill_v2_error_count += outcome.v2_errors
        telemetry = (outcome.v2_payload or {}).get("telemetry") or {}
        RUN_STATUS.record_gap_fill(
            question.id_of_question,
            telemetry,
            completed=telemetry.get("stop_reason") in {"report", "briefing_only"}
            and (outcome.v2_result is None or bool(outcome.v2_result.findings)),
            errors=outcome.v2_errors,
        )
        if outcome.budget_cut:
            self._record_research_budget_cut(question, fast_path=fast_path)
        return outcome.research, outcome.v2_payload, outcome.v2_result

    # The attribute surface over ``degradation_views``. See docs/research.md "Orchestrator implementation notes".
    @property
    def prediction_market_degraded_count(self) -> int:
        return degradation_views.prediction_market_degraded_count()

    @property
    def prediction_market_source_loss_count(self) -> int:
        return degradation_views.prediction_market_source_loss_count()

    @property
    def provider_degradation_count(self) -> int:
        return degradation_views.provider_degradation_count()

    def log_provider_degradation_summary(self) -> None:
        degradation_views.log_provider_degradation_summary()

    def reset_run_degradation_counters(self) -> None:
        degradation_views.reset_run_degradation_counters()
