# Research Protocol Bench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run Haiku 5.5 as researcher and forecaster on the same unresolved questions under two research protocols (the production "simple" protocol and the restored Dec 11 "rigor" protocol), save complete traces, and score both arms when the questions resolve.

**Architecture:** `run_agentic_loop` gains one `protocol` argument; the production behaviour moves unchanged into `SimpleProtocol`, and the rigor protocol is experiment-only code under `metaculus_bot/backtest/live/rigor/`. A live runner in `metaculus_bot/backtest/live/` gathers one briefing per question, snapshots it, runs both arms concurrently on isolated copies, continues each conversation into a forecast, and writes `CallRow`s into a normal backtest run directory with a prospective manifest. Resolutions are written in later and the stored forecasts are scored without any model call.

**Tech Stack:** Python 3.12, uv, pytest + pytest-asyncio, Ruff (120 chars), basedpyright + ty, import-linter, litellm through OpenRouter.

**Spec:** `scratch_docs_and_planning/research_protocol_bench_design_2026-12-18.md` (read it first). Reviews behind it: `scratch/research_harness_bench_2026-12/review_astra.md`, `review_opus_seams.md`. The Dec 11 code is read with `git show 219bb4db:<path>`.

## Design finding to settle before Task 6's lint step

**Settled 2026-12-18 by the lead: the recommended two-clause rule below is adopted.**

The design fixes the detachment check by exempting "text inside quotation marks in `claim`" and says three of the six historical lint rejections quoted a source. In `scratch/residual_2026-12-11/dissent/harness/rejections.csv` none of the six claims has the likelihood word inside quotation marks (47084 "Most Probable (A)" is a scenario name; 47162 and the first 47190 row reproduce source wording without quote marks). The quotation-mark rule as written would not have accepted any of them. Recommended rule, which is what the Astra review asked for ("exempt verified attributed spans"): a likelihood word in `claim` is exempt when it sits inside double quotation marks **or** when the claim's words around it (the match plus one word on each side, whitespace- and case-normalized) appear verbatim in one of the finding's cited passages. Code checks it, and the researcher does not have to learn a quoting convention. Task 6 is written for this rule; if the operator keeps the quotation-mark rule alone, drop the second clause and its tests. The cited passage text for the six rows was not found in the harness directory, so the tests build passages by hand.

## Global Constraints

- Stay on branch `bench-bitter-vs-simple-research`. No paid command, no LLM or research API call, no workflow dispatch while building. Tests are self-contained (the autouse fixture blocks the network) and use fake LLMs and fake tools.
- Production behaviour of the simple protocol must not change: the research loop, the continuation and the forecaster outputs stay identical. The acceptance check for every task that touches `metaculus_bot/research/` or `metaculus_bot/forecaster.py` is that the existing `tests/test_agentic_*.py`, `tests/test_opus_continuation.py`, `tests/test_continuation_*.py`, `tests/test_research_*.py`, `tests/test_peer_transcript.py` pass **unedited**.
- Import-linter: `metaculus_bot.research` may not import `metaculus_bot.backtest`, and `metaculus_bot` may not import `scripts`. So the protocol interface lives in `research/agentic`, everything rigor or live lives in `backtest/live`, and anything shared with the probe is hoisted into the package.
- Model ids only in `llm_configs.py` and `constants.py`. The bench model is `model_by_label("haiku")` (`CROSS_POLLINATION_BENCH_HAIKU_MODEL`, `constants.py:56`). New constants go in `constants.py`; only Task 1 edits that file.
- Imports absolute and at module top. No broad `except`, no try/except "just in case"; raise early. A session failure of an expected kind is recorded as a row; anything else propagates and stops the run.
- Tests check behaviour, never prompt wording or constant values. pytest classes with fixtures.
- Marker and status strings are data contracts: add, never rename. New row statuses: `forecast_extracted`, `session_failed`, `briefing_done`.
- Keys: the live runner uses the production environment (`load_environment()`) and production key routing, so Haiku and the briefing providers bill the shared key where `should_route_via_donated_key` says so, with the personal key as fallback (shared-key use for backtests is authorized). It must not call `backtest.model_call.load_keys`: that removes the shared key from the environment (`model_call.py:95-104, 146-152`), which would silently move every loop and provider call to the personal key.
- Gates per task: targeted tests, `make lint`, `make typecheck`, `make lint_imports`. `make test` once, in Task 12.
- Commit by explicit path (`git commit -m "<imperative subject>" -- <paths>`), never `git add -A`, no AI attribution.
- Every task brief carries, verbatim: "Pre-existing findings in a file you edited are yours; fix them before you finish. One line of why inline at most; longer rationale goes to documentation." and "If what you find contradicts this brief, the brief is wrong: stop, lead your report with that, and do not patch around it. If another agent's changes or processes conflict with yours, stop and report to me; never revert, kill or work around them."

## Review Focus

1. A rigor tool result whose marked body would exceed the message cap: the `call again with start_char=` marker must survive and uncitable passages must be announced (Task 6 test).
2. A tool method string that main emits but the tier map does not know: the fetch floor would never clear and would read as a protocol effect (Task 6 test over `ladder_adapter._LOOP_METHOD`).
3. A rigor session that concludes cleanly: the continuation must not receive "Research interrupted ... No finished report" (Task 8 test).
4. An arm reading the other arm's fetched page from a cache, or the loop's own setup finding nothing because the cache is fresh (Task 4 and Task 10 tests).
5. A resumed run: a question whose briefing exists and one arm finished must reuse the snapshot, run only the missing arm, and mark the pair as resumed (Task 10 test).

## Decisions the design left to the builder

**Numbered passages.** `ToolOutcome` gets one neutral field, `sourced_texts: list[SourcedText]`, filled by the three tools whose result knows a URL per item (`search_news`, `search_web`, the known-API adapter). `format_tool_content` does not render it, so simple-arm tool text is unchanged. Passages are built on the rigor side by a pure function from (tool name, call arguments, outcome): per-item texts for the three tools above, paragraphs of the delivered body bound to the call's `url` argument for `fetch` and `read_document` (what Dec 11's `_source_text_passages(url, ...)` did), and one computed passage for a successful `run_python` call that declared `input_files`. Dec 11's position-stamped pagination and row-level table passages are not ported: main sizes the fetch window to the full body budget, and large tables now go to the workspace and Python. Passages are marked inline as `[ev_N]` with a short legend, and the rigor arm's tool message cap is `max_result_chars + RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS` so the page text per window is the same in both arms.

**Computed evidence is weaker than on Dec 11.** Then each `run_python` call was a fresh process; main keeps one interpreter per question, so a declared input no longer bounds what the code read. The rule is restored as written (success, declared inputs, non-empty output) and this is listed under limitations in the report.

**Protocol seam.** A `ResearchProtocol` object owns: tool schemas, tool specs, batch execution (admission, internal tools, delivery), the no-tool-call turn, the stop condition, the budget line, finalization (findings text, interruption note, continuation messages), the pre-research forecast and a protocol archive. The loop also takes a protocol-independent `tool_observer` so the bench can count fetches, cache hits and paid reads the same way in both arms.

**Isolation.** `run_cache` and `document_cache` state moves behind a ContextVar that defaults to today's module-level stores; `cache_scope()` installs fresh stores for one task tree. The briefing runs in its own scope; resolution-source files are materialized into the briefing workspace and resolution images are normalized there, so each arm starts from a copy of the workspace directory and the snapshot images and never needs the briefing's cache.

**Scoring.** The forecast is extracted once, on the run day, with the production ladder, and stored on the row (`forecast_extracted`). After resolution the stored forecast is scored with no model call. This replaces the design's "rows wait at `reply_received`, `rescore_pending` scores them": `rescore_pending` re-runs extraction (with a paid parser) after the answer is public, and `_ExperimentRunner` cannot load a manifest without resolutions. `reply_scoring.score_reply` is split into extract and score so both paths share the code.

**Spend.** Session and continuation completions are costed from the responses the session's `llm_call` wrapper sees (`model_call.charged_usd`). Tool-side and briefing completions (page digests, provider LLM calls) are attributed through a spend owner (`<qid>:briefing`, `<qid>:simple`, `<qid>:rigor`) and summed from the reported cost. Exa searches, AskNews calls and personal-key Gemini reads report no cost and the repo holds no unit price for them, so they are counted per owner and shown as counts in the plan and the report; the `--budget-usd` guard covers OpenRouter spend. This is narrower than the design's wording and needs the operator's eye.

**Rigor differs from Dec 11 in more than the two approved fixes.** No row-level or paginated passages; `[ev_N]` markers with a legend instead of a header block per passage; a larger tool-message cap in that arm; weaker computed evidence; the lint exemption above. Each follows from running on main's harness, and each is listed in the report's limitations.

**Peer inputs for the rigor arm.** At `219bb4db` peers read the research bundle, which already carried the findings section, then the transcript (`forecaster.py:1008-1009` there). Main's `render_peer_transcript` withholds only `private_forecast`, so the rigor snapshot is built from a copy of the messages with `dry_run_forecast` removed from the `set_research_plan` arguments, as briefing, findings, transcript. It can be regenerated from the saved messages.

**Dropped from Dec 11.** `forward_image_ids` on `conclude` (main forwards every viewed image and the bench has no peer panel); `_check_url_provenance` and the quote matcher (no callers at `219bb4db`).

## File map

| File | Responsibility |
|---|---|
| `metaculus_bot/research/agentic/protocol.py` (new) | `ResearchProtocol`, `SimpleProtocol` |
| `metaculus_bot/research/agentic/loop.py`, `loop_state.py`, `types.py` | loop calls the protocol; additive result fields |
| `metaculus_bot/research/fetch_ladder/run_cache.py`, `research/document_cache.py` | `cache_scope()` |
| `metaculus_bot/research/orchestrator.py`, `research/agentic_gap_fill.py` | `gather_briefing`, `build_loop_inputs` factored out |
| `metaculus_bot/research/production_flags.py` (new) | research flags hoisted from the probe |
| `metaculus_bot/backtest/peer_snapshot.py` (new) | `make_snapshot` hoisted from `scripts/probes/peer_replay.py` |
| `metaculus_bot/backtest/live/rigor/{types,passages,findings,gates,schemas,prompt,protocol}.py` (new) | the rigor protocol |
| `metaculus_bot/backtest/live/{manifest,briefing,session,trace,runner,resolutions,estimate}.py` (new) | the live runner |
| `metaculus_bot/backtest/experiments/research_protocol.py` (new) | arms, config, report |
| `metaculus_bot/backtest/{cli,reply_scoring,experiment}.py`, `experiments/__init__.py` | subcommands, extract/score split, `LiveExperiment` |
| `metaculus_bot/credit_telemetry.py` | spend owner |

Run directory:

```
<run_dir>/manifest.json  run.json  run.log  calls.jsonl
  briefings/<qid>/briefing.json  briefing.md  workspace/  images/
  sessions/<qid>/<arm>/messages.json      every message, raw, research then continuation
  sessions/<qid>/<arm>/llm_calls.jsonl    one line per completion: phase, step, usage, cost, wall
  sessions/<qid>/<arm>/tool_events.jsonl  one line per executed tool call: name, arguments, status, method
  sessions/<qid>/<arm>/trace.md           the conversation rendered top to bottom for reading
  sessions/<qid>/<arm>/summary.json       telemetry, counts, rejections, spend, failure cause, parsed forecasts
  sessions/<qid>/<arm>/peer_inputs.json   what Astra and Sol would read
  sessions/<qid>/rigor/findings.md  protocol_archive.json
```

---

### Task 1: Constants, hoists and the shared result type (Luna xhigh)

**Files:** Modify `metaculus_bot/constants.py`, `metaculus_bot/research/agentic/types.py`, `scripts/probes/agent_forecaster_probe.py`, `scripts/probes/peer_replay.py`, `metaculus_bot/forecaster.py`. Create `metaculus_bot/research/production_flags.py`, `metaculus_bot/backtest/peer_snapshot.py`, `metaculus_bot/backtest/live/__init__.py`, `metaculus_bot/backtest/live/rigor/__init__.py`.

**Produces:**
- `constants.py`: `RESEARCH_PROTOCOL_BENCH_EFFORT = "high"`, `RESEARCH_PROTOCOL_BENCH_EVIDENCE_PASSAGE_MAX_CHARS = 1600`, `RESEARCH_PROTOCOL_BENCH_EVIDENCE_MARKUP_RESERVE_CHARS = 2000`, `RESEARCH_PROTOCOL_BENCH_MAX_GAPS = 4`, `RESEARCH_PROTOCOL_BENCH_MAX_PLAN_NUDGES = 2`, `RESEARCH_PROTOCOL_BENCH_MAX_CONCLUDE_REJECTIONS = 2`, `RESEARCH_PROTOCOL_BENCH_FETCH_FLOOR = 2`, `RESEARCH_PROTOCOL_BENCH_INTERNAL_TOOL_TIMEOUT_S = 5.0`, `RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS = frozenset({47078})`, `RESEARCH_PROTOCOL_BENCH_ORDER_SEED = 20261218`, and `RESEARCH_PROTOCOL_BENCH_BRIEFING_USD_ASSUMED` (derive it as described under Estimate in Task 10 and record the receipt in `docs/constants.md`). The other values are the Dec 11 ones (`git show 219bb4db:metaculus_bot/constants.py` lines 571-602, old `types.py:176-183`, `gates.py:215`).
- `research/agentic/types.py`: `class SourcedText(BaseModel)` with `source_url: str`, `text: str`, frozen; `ToolOutcome.sourced_texts: list[SourcedText] = Field(default_factory=list)`. Nothing fills or reads it yet.
- `research/production_flags.py`: `PRODUCTION_RESEARCH_FLAGS: dict[str, str]`, `apply_production_research_flags() -> None`, moved from the probe, which now imports them.
- `backtest/peer_snapshot.py`: `make_snapshot(question, member_research, chart_b64, peer_images) -> dict[str, Any]`, moved; `peer_replay.py` imports it.
- `forecaster.py`: `CONTINUATION_RESEARCH_POINTER = "Research is in the preceding conversation."` replacing the inline string at `forecaster.py:1172`.

- [ ] Move the code, update importers, run `uv run pytest tests/test_agent_forecaster_probe.py tests/test_opus_continuation.py tests/test_model_name_locations.py tests/test_constants.py -q` (expect pass unedited), `make lint typecheck lint_imports`.
- [ ] Commit: "Hoist probe helpers and add research protocol bench constants".

### Task 2: Protocol seam in the research loop (Astra medium; depends on 1)

**Files:** Create `metaculus_bot/research/agentic/protocol.py`, `tests/test_agentic_protocol.py`. Modify `loop.py`, `loop_state.py`, `dispatch.py`, `types.py`, `tool_schemas.py`. After Task 1 this task is the only writer of `types.py`.

**Produces:**

```python
# protocol.py
@dataclass(frozen=True)
class Finalization:
    findings_markdown: str
    interruption_note: str | None        # appended as a user message when not None
    continuation_messages: list[dict[str, Any]]   # what ContinuationContext carries

class ResearchProtocol(Protocol):
    name: str
    def tool_specs(self, tools: list[ToolSpec]) -> list[ToolSpec]: ...
    def tool_schemas(self, tools: list[ToolSpec]) -> list[dict[str, Any]]: ...
    def before_tools(self, state: _LoopState, assistant_text: str, tool_calls: list[_ToolCall]) -> None: ...
    async def execute_batch(self, tool_calls: list[_ToolCall], *, tools_by_name: dict[str, ToolSpec],
                            state: _LoopState, config: LoopConfig, now: Callable[[], float],
                            must_conclude: bool, observe: ToolObserver | None) -> None: ...
    def on_interrupted_response(self, state: _LoopState, tool_calls: list[_ToolCall], config: LoopConfig) -> None: ...
    def on_text_turn(self, state: _LoopState, text: str) -> str | None: ...   # a nudge to append, or None to end
    def should_stop(self, state: _LoopState) -> bool: ...
    def budget_line(self, state: _LoopState, config: LoopConfig, now: Callable[[], float]) -> str: ...
    def finalize(self, state: _LoopState) -> Finalization: ...
    def pre_research_forecast(self) -> dict[str, Any] | None: ...   # the structured payload as submitted
    def archive(self) -> dict[str, Any]: ...

ToolObserver = Callable[[str, dict[str, Any], ToolOutcome], None]   # name, arguments, outcome
class SimpleProtocol: ...   # today's behaviour; holds the opening private_forecast payload

# loop.py
async def run_agentic_loop(system_prompt, user_brief, tools, config, *, llm_call=None, log_prefix="",
    fallback_config=False, now=None, initial_images=None, resolution_source_urls=None,
    protocol: ResearchProtocol | None = None, tool_observer: ToolObserver | None = None) -> LoopResult
# dispatch.py (not loop.py: loop imports protocol for its default, and protocol needs this)
async def execute_external_call(call: _ToolCall, tools_by_name, config, *, max_chars: int | None = None,
    observe: ToolObserver | None = None) -> _ToolExecutionResult    # shared by both protocols

# additive fields
_ToolExecutionResult.outcome: ToolOutcome | None = None
_ToolExecutionResult.arguments: dict[str, Any] | None = None
LoopResult.pre_research_forecast: dict[str, Any] | None = None
LoopResult.protocol_archive: dict[str, Any] = field(default_factory=dict)
LoopResult.raw_messages: list[dict[str, Any]] = field(default_factory=list)   # state.messages, reasoning blocks kept
```

`protocol=None` means `SimpleProtocol()`. `SimpleProtocol` is the code now at `loop.py:82-104, 161-194, 346-348, 353-358, 361-363, 374-378, 408-415`, `loop_state.py:157-165` and `tool_schemas._tool_schemas`, moved, not rewritten. Import direction is `loop -> protocol -> dispatch, loop_state, tool_schemas`; `protocol` never imports `loop`. The dry-run parser (`_parse_dry_run_forecast`, `_summarize_dry_run`) moves with its caller and `loop` re-exports `_parse_dry_run_forecast`, which `tests/test_agentic_loop.py:5` imports. Two names are patched by tests and the probe and must keep resolving where they are patched: `metaculus_bot.research.agentic.loop.build_default_llm_call` (looked up through the `loop` module global inside `run_agentic_loop`; eight test sites) and `agentic_gap_fill.run_agentic_loop`. The `GHOST_PRE_JSON` line keeps its logger name `metaculus_bot.research.agentic.loop` (pass the logger or log from `loop`); check `rg -n "agentic.loop" tests scripts/telemetry` for assertions on it. The user-brief budget sentence (`loop.py:457`) is unchanged and shared.

- [ ] **Failing tests** in `tests/test_agentic_protocol.py` (class `TestProtocolSeam`, using `tests/agentic_fakes.py`):
  - `test_default_protocol_returns_opening_forecast`: opening `private_forecast` call with `posterior_prob=0.375` then a report; `result.pre_research_forecast["posterior_prob"] == 0.375`; a later `private_forecast` update does not replace it.
  - `test_text_turn_nudge_continues_once`: a stub protocol whose `on_text_turn` returns `"use tools"` the first time; the fake LLM is called again and the nudge is a user message in `result.raw_messages`.
  - `test_should_stop_ends_loop`, `test_finalize_controls_interruption_note_and_continuation_messages` (a stub returning `interruption_note=None` leaves no "Research interrupted" message in `result.continuation_context.messages`).
  - `test_tool_observer_sees_each_executed_call`: observer receives `("fetch", {"url": ...}, outcome)` once per executed call and not for budget-rejected calls.
- [ ] Run them (fail), implement, run `uv run pytest tests/test_agentic_protocol.py tests/test_agentic_loop.py tests/test_agentic_gap_fill.py tests/test_agentic_images.py tests/test_agentic_result_cap.py tests/test_opus_continuation.py tests/test_continuation_pipeline_e2e.py tests/test_peer_transcript.py tests/test_research_session.py tests/test_research_loop_fallback.py -q`; every pre-existing test passes with no edit.
- [ ] One-off check, not committed: run one scripted session from `tests/test_agentic_loop.py` on `HEAD~` and on the new code and diff `result.transcript` and the `RESEARCH_SESSION` log line.
- [ ] `make lint typecheck lint_imports`; commit "Pass a research protocol into the agentic loop".

### Task 3: Per-item sources on tool results (Luna xhigh; depends on 1; parallel with 2)

**Files:** Modify `research/agentic/tool_backends.py`, `tools.py` (`search_news`, `search_web` only), `research/known_api/adapters.py`. Test `tests/test_agentic_tools.py` (extend).

**Produces:** the three tools fill `ToolOutcome.sourced_texts` (type from Task 1). AskNews: one per article with a URL and a summary. Exa: one per highlight of a result with a URL (port `_asknews_evidence_passages`, `_exa_evidence_passages` from `219bb4db:.../tool_backends.py:124-196` without the rigor fields). Known API: `[SourcedText(result.source_url, result.content_markdown)]` when `status == "ok"`.

- [ ] Failing tests: for fake AskNews articles and Exa results, each `sourced_texts` item's text is a substring of `content_markdown` and carries that item's URL; `format_tool_content` output for the outcome equals the output with `sourced_texts` cleared; a known-API error outcome has none.
- [ ] Implement, run `uv run pytest tests/test_agentic_tools.py -q` plus the known-API tests (`rg -l known_api tests`), lint, typecheck; commit "Carry per-item sources on research tool results".

### Task 4: Scoped fetch and document caches (Astra medium; parallel with 2, 3)

**Files:** Modify `research/fetch_ladder/run_cache.py`, `research/document_cache.py`. Test `tests/resolution_source/test_run_cache_scope.py` (new).

**Produces:** `run_cache.cache_scope() -> ContextManager[None]`: inside it, `run_cache`'s entry cache, alias index, digest cache, digest tasks and waiters and `document_cache`'s documents are fresh and private to the current context and the tasks it creates. Outside any scope the module behaves exactly as today (`clear()` and `clear_document_cache()` act on the current scope).

- [ ] Failing tests (class `TestCacheScope`): a `put` inside a scope is invisible outside and in a sibling scope run concurrently with `asyncio.gather`; a `put` made before entering is invisible inside; a task created inside a scope sees the scope's entries; `cached_document` follows the same rule; `memoized_digest` computes once per scope.
- [ ] Implement with one ContextVar holding a store dataclass whose default is the module-level store. Run `uv run pytest tests/resolution_source tests/test_fetch_ladder_local_sources.py tests/test_local_source_tools.py tests/test_page_digest.py -q` (unedited tests pass), lint, typecheck; commit "Scope the fetch and document caches to a context".

### Task 5: Briefing and loop-input seams (Luna xhigh; depends on 2)

**Files:** Modify `research/orchestrator.py`, `research/agentic_gap_fill.py`. Tests `tests/test_research_session.py`, `tests/test_agentic_gap_fill.py` (extend).

**Produces:**

```python
# orchestrator.py
@dataclass(frozen=True)
class Briefing:
    research: str
    provider_results: list[ProviderResult]
    asknews_raw: Any
    resolution_source_urls: list[str]
    resolution_image_urls: list[str]
class ResearchOrchestrator:
    async def gather_briefing(self, question, time_budget=None, *, fast_path: bool = False) -> Briefing
# agentic_gap_fill.py
@dataclass(frozen=True)
class LoopInputs:
    system_prompt: str
    user_brief: str
    bin_labels: tuple[str, ...] | None
    question_ref: str
def build_loop_inputs(question: SupportedQuestion, bundle_markdown: str, *, today: str) -> LoopInputs
async def resolution_image_views(urls: list[str]) -> list[ImageView]      # today's _resolution_image_views, made public
```

`_gather_research` calls `gather_briefing` for its first half (`orchestrator.py:189-204` plus the two `details` lookups at 210-218) and `run_gap_fill_v2` calls `build_loop_inputs` for `agentic_gap_fill.py:223-227, 236`. No behaviour change.

- [ ] Failing tests: `gather_briefing` with fake providers returns the merged research and the resolution-source URL lists and never calls `run_gap_fill_passes`; `build_loop_inputs` renders for binary, multiple choice, numeric, discrete and date questions with no unfilled braces and its brief contains the bundle text.
- [ ] Implement; run `uv run pytest tests/test_research_session.py tests/test_agentic_gap_fill.py tests/test_research_loop_fallback.py tests/test_agentic_driver_prompt.py -q` and the orchestrator tests (`rg -l ResearchOrchestrator tests`); lint, typecheck; commit "Expose briefing gathering and loop input construction".

### Task 6: Rigor core, pure logic (Astra medium; depends on 1, 3; parallel with 2, 4, 5)

**Files:** Create `backtest/live/rigor/{types,passages,findings,gates,schemas}.py`, tests `tests/backtest/test_research_rigor_{passages,findings,gates}.py`.

Port from `219bb4db`: `types.py:27-56, 81-163`; `loop.py:125-239` (`_materialize_text_proposal`, `_finding_provenance_reason`, `_project_finding_identity`, `_validate_findings_payload`); `gates.py` (all but `_check_url_provenance`); `artifact.py` (all); `provenance.py:40-122, 272-345` (`_METHOD_TO_TIER`, `_normalize_url`, `_iter_normalized_urls`, `_surfaced_urls`, `_harvest_verification_tiers`); `tool_schemas._internal_tool_schemas`; `source_evidence.bounded_passages`. Port the code, not the design's summary of it (the lint also scans `topic` and `visual_observation`; the fetch floor is `gates.py:300-313`).

**Produces:**

```python
# types.py: EvidencePassage, DeliveredEvidence, FindingSupport, Finding, PlannedGap, ResearchPlan, GapAccountingEntry (as Dec 11)
@dataclass
class RigorState:
    research_plan: ResearchPlan | None = None
    plan_nudges: int = 0
    plan_skipped: bool = False
    findings: list[Finding]; seen_finding_keys: dict[str, int]; pending_leads: list[str]
    delivered_evidence: dict[str, DeliveredEvidence]; next_evidence_number: int = 1; next_finding_number: int = 1
    url_best_tier: dict[str, str]
    nudged_for_no_action: bool = False; explicit_conclude: bool = False
    conclude_gate_rejections: int = 0; lint_rejections: int = 0; provenance_rejections: int = 0
    rejections: list[dict[str, Any]]      # {"step", "gate": "plan"|"findings"|"conclude", "reason", "tool_call_id"}
# passages.py
def passages_for(tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome, *, workspace_sources: dict[str, str]) -> list[EvidencePassage]
def mark_passages(body: str, passages: list[EvidencePassage], *, first_number: int, max_markup_chars: int,
                  tool_call_id: str) -> tuple[str, list[DeliveredEvidence]]
def tier_updates(tool_name: str, arguments: dict[str, Any], outcome: ToolOutcome) -> dict[str, str]
# findings.py
def detachment_lint(finding: Finding) -> list[str]
def validate_findings(raw: Any, state: RigorState, *, label: str, delivered_image_ids: set[str],
                      image_sources: dict[str, set[str]]) -> FindingsValidation
def bank_findings(state: RigorState, accepted: list[Finding]) -> tuple[int, int]
def render_findings(findings: list[Finding], pending_leads: list[str]) -> str
# gates.py
def coerce_planned_gaps(raw: Any, *, max_gaps: int) -> tuple[list[PlannedGap], list[str]]
def conclude_gate_debts(state: RigorState, arguments: dict[str, Any], *, external_calls: int) -> list[str]
# schemas.py
INTERNAL_TOOL_NAMES = ("set_research_plan", "record_findings", "conclude")
def internal_tool_schemas() -> list[dict[str, Any]]            # Dec 11 schemas minus forward_image_ids
RIGOR_RUN_PYTHON_PARAMETERS: dict[str, Any]                    # code + input_files
```

`passages_for` rules, in order: no passages unless `outcome.status == "ok"` and the method has a tier and is not `local_navigation`; `sourced_texts` present: one passage per item whose text is in the body and within the passage cap, origin `provider_summary` for `search`/`news`, `structured_data` for `known_api`; `run_python`: one passage `"Code:\n...\nInput files: ...\nOutput:\n..."` clipped to the cap, source `workspace_sources[input_files[0]]`, origin `structured_data`, only with declared inputs that are all workspace source names and non-empty output; a `url` argument (`fetch`, `read_document`): `bounded_passages` over the body's paragraphs, skipping presentation lines (the Dec 11 prefixes at old `tools.py:157`, image-lead blocks, the truncation marker), origin `generated_answer` when the method is `document` else `source_text`; anything else: none.

Two changes to Dec 11, and only these: `_materialize_text_proposal` has no per-finding evidence cap; `detachment_lint(finding)` skips a match in `claim` that is inside straight or curly double quotation marks or whose three-word window is verbatim in one of `finding.supports` (see "Design finding" above; the lint therefore runs after materialization, as on Dec 11).

- [ ] **Failing tests.** Copy the six lint rows of `scratch/residual_2026-12-11/dissent/harness/rejections.csv` (reason starts "claim contains banned register") into the test file as fixtures; `scratch/` is gitignored, so the test must not read the CSV.
  - `TestDetachmentLint`: each of the six claims is rejected when its cited passage does not contain the words around the match, and accepted when the passage does (hand-built passages; 47162 has two matches and needs both covered); a match inside double quotation marks is accepted with no supporting passage; `derivation` and `quote` are never scanned; an unsupported "likely" in `topic` fails.
  - `TestMaterialize`: a typed `quote`, `retrieved_how`, `verification_tier`, `supports` or `finding_id` is rejected with the code-owned-fields reason; an unknown ref is rejected; a finding citing two passages totalling 3,200 characters is accepted and its `supports` carry each passage's text, URL, method and ref; `source_url` that disagrees with the first ref is rejected; `evidence_kind="run_python"` citing a fetched passage is rejected.
  - `TestPassages`: a fetch body of three paragraphs yields three passages bound to the call URL; a `document` read yields `generated_answer`; search results built by the real `_format_exa_results` yield one passage per highlight with that result's URL; `run_python` without `input_files`, with an unknown file, with `status="error"` or with empty output yields none; error, blocked and `local_navigation` outcomes yield none.
  - `TestMarkPassages`: every delivered ref appears once in the marked body immediately before its passage text; refs continue from `first_number`; when markup would exceed `max_markup_chars` the remaining passages are not delivered, a notice says how many, and a trailing `call again with start_char=` marker is still the last line.
  - `TestTiers`: every value of `ladder_adapter._LOOP_METHOD` and each method constant the tools module exports (`LOCAL_SOURCE_METHOD`, `DIGEST_LOCAL_METHOD`, `KNOWN_API_METHOD`, `"document"`, `"cache"`, `"run_python"`, `"search"`, `"news"`) is either tiered or in an explicit `UNTIERED_METHODS` set; a blocked fetch grants no tier; a fetched-class call tiers only its `url` argument.
  - `TestGates`: a plan with valid gaps and an unparseable forecast is accepted; a plan with no valid gap is rejected; conclude debts list a missing gap id, too few external calls, and an unmet fetch floor (two distinct successful fetched URLs, or one plus a fetch verb on both top gaps), and are empty when all three hold; banking deduplicates by content and replaces by `replaces_finding_id`.
- [ ] Implement; `uv run pytest tests/backtest/test_research_rigor_passages.py tests/backtest/test_research_rigor_findings.py tests/backtest/test_research_rigor_gates.py -q`; lint, typecheck, lint_imports; commit "Restore the Dec 11 findings, passages and gates for the bench".

### Task 7: Rigor driver prompt (Opus high: wording and judgment about what is dead; depends on 1; parallel with 6)

**Files:** Create `backtest/live/rigor/prompt.py`, `tests/backtest/test_research_rigor_prompt.py`.

**Produces:** `build_rigor_system_prompt(today: str) -> str` and `RIGOR_RUN_PYTHON_DESCRIPTION: str`. The user brief is the production `build_user_brief` in both arms.

Start from `git show 219bb4db:metaculus_bot/research/agentic/driver_prompt.py` (`_SYSTEM_PROMPT_TEMPLATE` and the four rule constants, lines 36-292) and old `tool_descriptions.py`. Edit only sentences that name a mechanism main no longer has or now does differently. Check each of these against main before deciding: the 3,000-character per-finding evidence limit (removed); `forward_image_ids` (removed); row-level and paginated local-source passages and `workspace_file_brief` wording (main lists files through `workspace.inventory()` and pages large outputs to `../outputs/N.txt`); the fresh-process `run_python` (main keeps one interpreter per question); the evidence block header format (now `[ev_N]` markers with a legend, Task 6); tool names, parameters and budgets that differ in `tool_descriptions.py` on main. Internal tool names and fields are those in Task 6's `schemas.py`. Keep everything else verbatim, including the plan-first rule, the detachment rule and "call conclude". Deliver a short list of every sentence changed and why in the task report; that list goes into `docs/operations.md` in Task 12.

- [ ] Failing test (formatter only): `build_rigor_system_prompt("2026-12-19")` contains the date, has no unfilled `{` placeholders, and names every tool in `INTERNAL_TOOL_NAMES` (read from the schema module, not typed in the test).
- [ ] Write the prompt; run the test, lint, typecheck; commit "Restore the Dec 11 research prompt for the bench".

### Task 8: RigorProtocol (Astra medium; depends on 2, 6, 7)

**Files:** Create `backtest/live/rigor/protocol.py`, `tests/backtest/test_research_rigor_protocol.py`.

**Produces:** `class RigorProtocol` implementing `ResearchProtocol` with `name = "rigor"` and a `state: RigorState`.
- `tool_specs`: replaces `run_python` with a handler `(code, input_files=None)` that rejects names not in `workspace.get().sources` ("Input files must be names delivered by fetch.") and otherwise calls the production handler; parameters `RIGOR_RUN_PYTHON_PARAMETERS`.
- `tool_schemas`: `internal_tool_schemas()` then the external tools; no `private_forecast`.
- `execute_batch`: Dec 11 admission (old `dispatch.py:176-230`): internal tools always admitted and counted in `telemetry.tool_calls`; external calls rejected past the budget or under `must_conclude` with the Dec 11 budget text, and rejected by the plan gate until a plan exists, one nudge per batch, soft-continue after `RESEARCH_PROTOCOL_BENCH_MAX_PLAN_NUDGES`. Internal handlers are old `loop.py:242-346` on `RigorState`. External calls run through `execute_external_call` with `max_chars = config.max_result_chars + RESERVE`; then `passages_for` + `mark_passages` rewrite the body, `tier_updates` feed `url_best_tier`. Every rejection is appended to `state.rejections`.
- `on_text_turn`: first time returns `"call conclude or use tools"`, second time ends. `should_stop`: after an accepted `conclude`. `budget_line`: Dec 11 wording with the plan gap ids (old `loop_state.py` `_budget_line`, `_plan_gaps_suffix`).
- `finalize`: `render_findings`; `interruption_note=None`; continuation messages are the raw conversation with a trailing nudge removed (old `loop.py:644-657`). Sets `telemetry.stop_reason` to `concluded`, `no_action` or leaves the loop's own (`deadline`, `step_limit`, `error`, `refusal`, `length`).
- `pre_research_forecast`: the plan's `dry_run_forecast`. `archive`: plan, findings, pending leads, delivered evidence, rejections, counters.

- [ ] **Failing tests** (class `TestRigorLoop`, each drives `run_agentic_loop(..., protocol=RigorProtocol(...))` with `FakeLlm` and fake tools):
  - `test_plan_gate`: a fetch before any plan gets the plan-required error and the tool handler is not called; after `set_research_plan` the fetch runs; two gated batches without a plan then let the third run and mark `plan_skipped`.
  - `test_evidence_refs_round_trip`: the fetch result the model sees contains `[ev_1]`; `record_findings` citing `ev_1` banks a finding whose support quote equals the passage text and whose URL is the fetched URL; citing `ev_99` or typing a `quote` is rejected and recorded in `archive()["rejections"]`.
  - `test_detachment_exemption`: a "will likely" claim citing a passage without those words is rejected; the same claim citing a passage that contains them is banked; the words inside double quotation marks are banked.
  - `test_conclude_gate`: conclude without gap accounting is rejected twice with the debts listed, the third conclude is accepted; with full accounting and two successful fetches the first conclude is accepted.
  - `test_internal_tools_admitted_past_deadline`: with a fake clock past the conclude threshold and the call cap reached, a fetch is rejected while `record_findings` and `conclude` in the same batch run and count in `telemetry.tool_calls`.
  - `test_one_nudge`: a text-only turn gets the nudge once; a second text-only turn ends research; the continuation messages do not end with the nudge.
  - `test_clean_conclude_has_no_interruption_note`; `test_pre_research_forecast_is_the_plan_forecast`; `test_computed_evidence_needs_declared_inputs` (with a workspace holding one source file and a faked `run_python` handler).
- [ ] Implement; run the file plus `tests/test_agentic_protocol.py`; lint, typecheck, lint_imports; commit "Add the rigor research protocol".

### Task 9: Prospective manifest, extract/score split, spend owner (Astra medium; depends on 1; parallel with 2-8)

**Files:** Modify `backtest/reply_scoring.py`, `backtest/experiment.py`, `credit_telemetry.py`. Create `backtest/live/manifest.py`, `backtest/live/resolutions.py`, tests `tests/backtest/test_backtest_live_manifest.py`, `test_backtest_live_resolutions.py`; extend `tests/backtest/test_backtest_common.py` (or the file that tests `score_reply`) and the credit telemetry tests.

**Produces:**

```python
# reply_scoring.py
@dataclass(frozen=True)
class Extracted:
    forecast: Any; rung: str; block_present: bool
    cdf: list[float] | None = None; stated_percentiles: list[list[float]] | None = None; discrete_vote: bool | None = None
async def extract_reply(question, text, parser_llm, *, model_name: str, resolve_discrete_vote: bool = False) -> Extracted
def score_extracted(extracted: Extracted, question, resolution: Resolution) -> Scored
# score_reply = score_extracted(await extract_reply(...)); results unchanged
STATUS_FORECAST_EXTRACTED = "forecast_extracted"; STATUS_SESSION_FAILED = "session_failed"; STATUS_BRIEFING_DONE = "briefing_done"
# experiment.py
@dataclass(frozen=True)
class LiveExperiment:
    name: str; arms: tuple[str, ...]; model_label: str; write_report: Callable[[ReportInputs], None]
# live/manifest.py
def post_id_for_question(question_id: int, archive_dir: Path) -> int        # newest by_qid record
def build_prospective_manifest(question_ids: Sequence[int], *, archive_dir: Path, fetch: QuestionFetch = fetch_question,
                               now: datetime) -> Manifest
def live_question(entry: ManifestQuestion) -> MetaculusQuestion             # rebuild_question(entry)
# live/resolutions.py
def refresh_resolutions(run_dir: Path, *, fetch: QuestionFetch = fetch_question) -> dict[int, str]   # qid -> resolved|open|annulled
def score_stored_forecasts(run_dir: Path) -> int                            # rows moved to "scored"
# credit_telemetry.py
spend_owner: ContextVar[str | None]
def owner_spend_usd(owner: str) -> float
def owner_call_counts(owner: str) -> dict[str, int]                         # role -> calls
```

A prospective `ManifestQuestion` has `resolution_raw=""`, `resolution_parsed=None`, `api_resolution_string=None`, `archive_timestamp` = run time, `research_sha256=""`, `research_chars=0`, `production_forecast={}`, `production_spot_peer_score=None`, and `question_json` as fetched (bounds, options, background kept; the question is not passed through `prepare_question_for_backtest`). A fetched question that already has a resolution raises. `refresh_resolutions` fills `resolution_raw`, `resolution_parsed`, `api_resolution_string` using the same parsing the performance dataset uses for a resolved API question (find it from `performance_analysis`; do not write a second parser) and never touches `question_json`. `score_stored_forecasts` scores `forecast_extracted` rows of resolved questions from `row.forecast` (binary probability, option vector, CDF) through `score_extracted` and appends the row as `scored`; annulled questions are left alone.

Spend owner: every completion made while `spend_owner` is set in the calling context is added to that owner's total, including one made by a `GeneralLlm` built before the context was entered and one made inside `asyncio.to_thread`. Read the ContextVar in the tracker callback first; if the callback does not run in the caller's context, stamp the owner into the call metadata in `llm_call_metadata` and in `GeneralLlm` invocations instead. The tests below decide.

- [ ] **Failing tests:** `score_reply` equals `score_extracted(extract_reply())` on the existing binary, multiple-choice and numeric fixtures; prospective manifest round-trips through `write_manifest`/`load_manifest` with null resolutions and raises on a resolved question; refresh writes a boolean, an option string, a float and an out-of-bounds label and leaves an open question null; stored forecasts score to the same value as `score_reply` on the same reply and no parser is called; two concurrent tasks with different owners making `litellm.acompletion(mock_response=...)` calls land in separate owner totals, and the role ledger total is unchanged from today.
- [ ] Implement; `uv run pytest tests/backtest -q -k "live or common or spend or scoring"` and the credit telemetry tests (`rg -l credit_telemetry tests`); lint, typecheck; commit "Add prospective manifests, stored-forecast scoring and spend owners".

### Task 10: Live briefing, session, runner and CLI (Astra medium, three sequential subtasks)

The interfaces below are shared; the work splits into three subtasks, each with its own tests and commit, so a reviewer can reject one and pass its neighbour.

| Subtask | Depends on | Files | Tests |
|---|---|---|---|
| 10a Briefing snapshot and experiment config | 4, 5, 9 | `backtest/live/briefing.py`, `backtest/experiments/research_protocol.py` (arms and config; the report is Task 11), `backtest/experiments/__init__.py` (`LIVE_EXPERIMENTS`) | `tests/backtest/test_backtest_live_briefing.py` |
| 10b Session and trace | 2, 8, 9, 10a | `backtest/live/session.py`, `trace.py` | `tests/backtest/test_backtest_live_session.py` |
| 10c Runner, estimate, CLI, end-to-end test | 10b | `backtest/live/runner.py`, `estimate.py`, `backtest/cli.py` | `tests/backtest/test_backtest_live_e2e.py`, `test_backtest_live_cli.py` |

10a tests: a snapshot round-trips through `load_snapshot` (text, workspace files and state, images, flags); `arm_workspace` gives two independent copies; the fake `gather` runs inside a cache scope that the caller's scope cannot see; a same-quantity market in the fake provider result lands in `market_flags`. 10b tests: one arm session with fakes writes every trace file, a `forecast_extracted` final row and a pre-research row; each failure kind listed under Rows yields `session_failed` with its cause; an unexpected exception propagates.

**Produces:**

```python
# experiments/research_protocol.py
SIMPLE_ARM, RIGOR_ARM = "simple", "rigor"; PRE_SUFFIX = "_pre"; BRIEFING_ARM = "briefing"
def protocol_for(arm: str) -> ResearchProtocol
def system_prompt_for(arm: str, inputs: LoopInputs, today: str) -> str
RESEARCH_PROTOCOL: LiveExperiment
# live/briefing.py
@dataclass(frozen=True)
class BriefingSnapshot:
    question_id: int; research: str; workspace_dir: Path; workspace_state: dict[str, Any]
    images: list[ImageView]; provider_results: list[dict[str, Any]]; market_flags: list[dict[str, Any]]
    spend_usd: float; unpriced_calls: dict[str, int]; started_utc: str; finished_utc: str
async def gather_and_snapshot(question, directory: Path, *, gather: GatherBriefing) -> BriefingSnapshot
def load_snapshot(directory: Path) -> BriefingSnapshot
def arm_workspace(snapshot: BriefingSnapshot) -> tuple[TemporaryDirectory[str], PythonWorkspace]   # a copy
# live/session.py
@dataclass(frozen=True)
class SessionResult:
    final_row: CallRow; pre_row: CallRow
async def run_session(question, snapshot, arm: str, *, deps: LiveDeps, options: LiveOptions, directory: Path) -> SessionResult
# live/runner.py
@dataclass(frozen=True)
class LiveOptions:
    experiment: LiveExperiment; question_ids: tuple[int, ...] | None; effort: str
    budget_usd: float; question_concurrency: int
@dataclass(frozen=True)
class LiveDeps:
    gather: GatherBriefing; build_tools: Callable[..., list[ToolSpec]]; llm_call_for: Callable[[LoopConfig], LlmCall]
    parser_factory: Callable[[str], GeneralLlm]; now: Callable[[], float]
async def run_live(run_dir: Path, options: LiveOptions, *, deps: LiveDeps | None = None) -> int
# live/estimate.py
def estimate_live(manifest, rows, options, *, calibrate_from: Path | None) -> dict[str, Any]
```

Behaviour:
- **Briefing**, once per question, inside `cache_scope()` and a fresh workspace, with `spend_owner` set and `apply_production_research_flags()` applied: the default `gather` builds a `TemplateForecaster` as the probe's `build_forecaster` does (`is_benchmarking=False`, `publish_reports_to_metaculus=False`) and calls its orchestrator's `gather_briefing` (`forecaster.py:388`). Then every resolution-source URL is materialized into the workspace (`materialize_cached_file`) and `resolution_image_views` is computed, all before leaving the scope. Saved: `briefing.md`, `briefing.json` (provider results, URLs, flags, spend, workspace `sources`/`latest`/`dates`/`content_types`/`used`), the workspace directory, the images. A `briefing` row with status `briefing_done` and the briefing's cost is appended. An existing snapshot is loaded, never regathered.
- **Flags**: `market_flags` lists same-quantity markets in the fresh snapshot. Read them from the prediction-market provider result's structured `details` if it carries the relation label; otherwise parse the snapshot table by column name (the lesson recorded in `selection.json` notes; `scratch/research_harness_bench_2026-12/filter.py` shows the columns). `nowcast` is membership in `RESEARCH_PROTOCOL_BENCH_NOWCAST_QIDS`. Both go on every row's `extra`; a flagged question still runs.
- **Session**, per arm, inside its own `cache_scope()`, with its own workspace copy set in `workspace_context`, its own `question_ladder_context` and tool set, and `spend_owner` set: `build_loop_inputs`; system prompt by arm; `LoopConfig(model=haiku.slug, reasoning_effort=options.effort, max_tool_calls, wall_deadline_s` from `GAP_FILL_V2_DEFAULT_CONFIG`, `conclude_threshold_s=GAP_FILL_V2_CONCLUDE_THRESHOLD)`, with no time budget (all 28 questions are closed; the research providers do not gate on question state, and the prompt window reads only open and resolution times, `prompts.py:146-166`); `run_agentic_loop(..., protocol=protocol_for(arm), tool_observer=..., initial_images=snapshot.images, resolution_source_urls=[])` with an `llm_call` wrapper that logs each completion. No fallback driver. Then the continuation: a `ContinuationForecaster` subclass in `session.py` that records each tool reply and drops an `input_files` argument before running Python; prompt `render_prompt(question, CONTINUATION_RESEARCH_POINTER)`; deadline `FORECASTER_SOFT_DEADLINE / 2`; no retry as a plain forecast. Verify first that `render_prompt` builds the same prompt `_run_forecast_on_binary/multiple_choice/numeric` send for a Metaculus question, and report a difference instead of working around it. The final answer text is appended to the saved messages.
- **Rows**: final row `(qid, arm, "haiku", 1)` with `reply_text`, then `extract_reply` fills `forecast`, `rung`, `block_present` and the status becomes `forecast_extracted` (or `extraction_failed`/`build_failed`/`unit_mismatch` as in `runner.score`). Pre-research row `(qid, arm + "_pre", "haiku", 1)`: the submitted payload rendered as a fenced STRUCTURED FORECAST block and extracted the same way; `session_failed` with cause `no_pre_forecast` when absent. A session with no continuation context, a refusal, a `ContinuationStepExhaustedError`, a continuation timeout, an empty continuation or an `openai.OpenAIError` is a `session_failed` final row with the cause; any other exception propagates. `extra` on the final row: effort, stop reason, failure cause, wall seconds, steps, tool calls, per-tool counts, distinct successful fetch URLs, cache hits (observer events with method `cache`), paid document reads, plan and conclude rejections, lint and provenance rejections, findings banked, spend by role, unpriced call counts, flags, pair start times, `resumed`. `cost_usd` is the session's completions (from the wrapper) plus the owner's tool-side total; `key_alias` is the key the completions billed.
- **Traces**: the files in the run-directory map. `messages.json` is `LoopResult.raw_messages` plus the continuation turns, so reasoning blocks, tool calls, tool results, gate rejections and nudges are all present in order. `peer_inputs.json` is `make_snapshot(question, f"{briefing}\n\n---\n\n{render_peer_transcript(...)}", None, tuple(result.peer_images))`, the composition at `forecaster.py:1017-1021`; for the rigor arm see "Peer inputs for the rigor arm" above. The rigor arm also writes `findings.md` and `protocol_archive.json`. Continuation workspaces are cleaned up.
- **Runner**: `RunLock` and `run_logging`; `run.json` records the experiment, effort, model metadata and a question order shuffled once with `RESEARCH_PROTOCOL_BENCH_ORDER_SEED` and reused on resume; changing the effort on a run directory that has rows raises. Per question: briefing, then both arms with `asyncio.gather`. Resume: an arm with a terminal row is skipped; a pair completed across invocations is marked `resumed`. Budget: `InvocationBudget(options.budget_usd)`; a question starts only if the budget affords the per-question estimate, spend is added from owner totals as each briefing and session ends, and the run stops starting questions once the budget is reached (an in-flight question can overshoot by at most its own cost). `install_role_spend_tracker()` as in `_ExperimentRunner.prepare`; no `load_keys` (see Global Constraints). Exit code 1 when the budget stopped the run.
- **Estimate**: without `calibrate_from`, an upper bound per session from the model's uncached prices in `models.py`: `max_steps` turns, each re-reading a prompt that grows by `max_result_chars` per tool call up to `max_tool_calls`, plus the continuation, plus a per-question briefing term. The briefing term cannot come from token counts: take it from production's per-role spend, the mean per question of the non-forecaster, non-driver roles in recent `CREDIT_ROLE_SPEND` lines (`make cost_report` and `backtests/telemetry_archive`, both free), read once and stored as `RESEARCH_PROTOCOL_BENCH_BRIEFING_USD_ASSUMED` with its receipt in `docs/constants.md`. The output names every assumption and says the figure is an upper bound for sessions and a production average for briefings. With `calibrate_from`, the mean measured cost per arm and per briefing from that run's rows replaces both. Unpriced provider calls are reported as maximum counts.
- **CLI** (each subcommand takes `--run-dir`):
  - `live-manifest --questions <qid ...> [--archive-dir backtests/research_archive/by_qid]` writes `manifest.json` (Metaculus reads only).
  - `live-plan --experiment research_protocol [--questions ...] [--effort high] [--calibrate-from <run_dir>]` prints the estimate; free.
  - `live-run --experiment research_protocol --budget-usd X --i-accept-spend [--questions ...] [--effort high] [--question-concurrency 1]`; refuses without both flags.
  - `refresh-resolutions` runs `refresh_resolutions` then `score_stored_forecasts`; Metaculus reads only.
  - `report --experiment research_protocol` accepts live experiments; `plan` and `run` do not list them.

- [ ] **Failing end-to-end test** `tests/backtest/test_backtest_live_e2e.py::TestLiveBench`: a prospective manifest of one binary, one multiple-choice and one numeric question, each closed and unresolved with a close time in the past (extend `backtest_fakes._question`); `LiveDeps` with a fake `gather` that writes one file into the workspace and puts one page into `run_cache`, fake tools (`fetch`, `search_web`, `run_python`) and a scripted LLM per arm. The rigor script walks every gate: fetch before plan, plan, fetch, a rejected typed quote, an accepted `evidence_refs` finding, a rejected unquoted "likely", an accepted quoted one, a rejected conclude, an accepted conclude. The simple script: opening `private_forecast`, a fetch, a report. Both end with a STRUCTURED FORECAST continuation. Assertions:
  - `calls.jsonl` holds, per question, one `briefing` row and `simple`, `rigor`, `simple_pre`, `rigor_pre` rows with status `forecast_extracted` and a stored forecast; the `gather` fake ran once per question.
  - Each arm's `messages.json` contains the system prompt, every scripted assistant turn, one tool message per tool call including each rejection text, the continuation instruction and the final answer; `summary.json` holds both parsed forecasts and, for rigor, one plan rejection, two findings rejections and one conclude rejection; `trace.md`, `tool_events.jsonl`, `llm_calls.jsonl`, `peer_inputs.json` exist and the rigor arm has `findings.md`.
  - Isolation: the page the fake `gather` cached is not a cache hit in either arm; a file one arm's fake `run_python` writes is absent from the other arm's workspace; both arms see the briefing file.
  - A second `run_live` on the same directory makes no LLM call. Deleting one arm's rows and rerunning runs only that arm, reuses the snapshot and sets `extra["resumed"]`.
  - A scripted continuation that never emits a forecast yields `session_failed` with its cause and the other arm is unaffected; a fake tool raising `AssertionError` inside the runner's own code path propagates.
  - With `budget_usd` below one question's estimate no question starts and the exit code is 1.
  - After `refresh_resolutions` with a fake fetch that resolves two questions, `score_stored_forecasts` scores their four rows each and leaves the third question's rows unscored.
- [ ] **Failing CLI tests** `test_backtest_live_cli.py`: `live-run` without `--i-accept-spend` or `--budget-usd` exits with an argparse error; `live-plan` prints JSON with a per-question and a total estimate and makes no call; `run --experiment research_protocol` is rejected.
- [ ] For each subtask in order: write its failing tests, implement, run its test files, lint, typecheck, lint_imports, commit ("Snapshot live briefings for the research protocol bench", "Run and trace one research protocol session", "Add the live research protocol runner and commands"). After 10c run `uv run pytest tests/backtest -q`.

### Task 11: Report (Astra medium; depends on 9 and 10a; parallel with 10b and 10c using the row schema above)

**Files:** Modify `backtest/experiments/research_protocol.py` (one line: point `RESEARCH_PROTOCOL.write_report` at this task's function, after 10a has committed the file). Create `backtest/live/report.py`, `tests/backtest/test_backtest_live_report.py`.

**Produces:** `write_live_report(inputs: ReportInputs) -> None` writing `report.json` and `report.md` to `inputs.output_dir`.
- Process table, available on the run day, per arm: sessions, completions and failures by cause, mean and median cost, wall time, tool calls, distinct fetches, cache hits, paid reads, plan and conclude rejections, findings banked, extraction rungs.
- Accuracy, over resolved questions only: per-question peer-scaled log score per arm (`metrics._peer_value`), the paired difference rigor minus simple with mean, median and a bootstrap 95% interval (reuse the bootstrap in `backtest/report.py` or `metrics.py`; do not write a new one and do not run the MCMC model, which 28 questions cannot support), the per-question swings, wins, losses and ties by question type, paired Brier on binary, and research gain per arm (final minus pre-research score) with its paired difference.
- Sensitivity reads: a failed session replaced by that arm's pre-research forecast; questions with `market_flags` or `nowcast` excluded.
- A limitations block: the design's limitations, the weaker computed-evidence rule, unpriced provider calls.

- [ ] Failing tests on hand-built rows: the paired difference and its sign for three questions with known scores; a question with one failed arm is excluded from the main difference and included in the substitution read; flagged questions drop out of the exclusion read; with no resolved question the report holds the process table and states that accuracy is pending.
- [ ] Implement; run the file; lint, typecheck; commit "Report the research protocol bench".

### Task 12: Documentation, full gates and the smoke command (Luna xhigh; depends on all)

**Files:** Modify `docs/operations.md` ("Backtesting": the live subcommands, the run-directory layout, the prompt-edit list from Task 7, the method-to-tier table), `docs/architecture.md` (the protocol seam and `backtest/live`), `CLAUDE.md` cost-gate table (one row for `live-run`; free list gains `live-manifest`, `live-plan`, `refresh-resolutions`), `.backlog` (task for the bench under task-80, noting the rigor code is experiment-only and is deleted or parked after the read).

- [ ] `make format lint typecheck lint_imports`, then `make test` once. Fix failures at their cause.
- [ ] Plan audit: check every task and every design section against `git diff main...HEAD --stat`; list anything not implemented.
- [ ] Free dry run, in the repo root:

```bash
make backtest ARGS="live-manifest --run-dir scratch/backtest_runs/research_protocol_smoke --questions 47085 47018 46524"
make backtest ARGS="live-plan --run-dir scratch/backtest_runs/research_protocol_smoke --experiment research_protocol --effort high"
```

- [ ] Commit "Document the research protocol bench". Stop here and hand the estimate to the operator.

## Smoke run (paid; the operator approved this one run, quote the `live-plan` estimate first)

Three questions resolving 2027-01-01, one per type, both arms, Haiku 5.5 at high effort: 47085 (multiple choice, Arena Creative Writing leaderboard; its archived resolution-source result lists a fetched dataset file), 47018 (numeric, Summit Greenland minimum temperature; resolution source read through the renderer and a document read in production), 46524 (binary, IOM Missing Migrants Mediterranean deaths; resolution source fetched). Their archived source maps read `huggingface.co: ok` (arena.ai gave no resolving content), `gml.noaa.gov#2: ok`, `missingmigrants.iom.int: ok`. Chosen from `backtests/research_archive/by_qid/<qid>.jsonl` resolution-source provider results with status `ok`; most archived records predate the `fetched_urls` field, so richness is judged from the rung counts.

```bash
tmux new-session -d -s research_protocol_smoke "set -o pipefail; cd /home/jan/workspace/metaculus-bot && make backtest ARGS='live-run --run-dir scratch/backtest_runs/research_protocol_smoke --experiment research_protocol --effort high --budget-usd <twice the live-plan total, rounded up> --i-accept-spend --question-concurrency 1' 2>&1 | tee ~/logs/research_protocol_smoke.log; echo EXITCODE=\$? >> ~/logs/research_protocol_smoke.log"
```

The budget is twice the estimate because the briefing term is a production average and the guard stops new questions once spend reaches the budget; quote both numbers to the operator. It writes `scratch/backtest_runs/research_protocol_smoke/` as mapped above: 3 briefings, 6 sessions, 15 rows (3 `briefing`, 6 final, 6 pre-research). It publishes nothing. QA before the 28-question run reads, for each of the six sessions, `trace.md` in full against `messages.json`, then `summary.json`, `tool_events.jsonl`, `peer_inputs.json`, the rigor `findings.md`, and the three `briefing.md` files. Then `make backtest ARGS="report --run-dir scratch/backtest_runs/research_protocol_smoke --experiment research_protocol"` for the process table, and `live-plan --calibrate-from scratch/backtest_runs/research_protocol_smoke` on a new run directory for the 28-question estimate. The bench uses its own run directory and its own approval.

## Dependencies and suggested models

Models follow the operator's guidance for this build: Astra through codex for complex, checkable work; Luna xhigh for simple work; Opus where the task is wording and judgment.

| Task | Depends on | Model |
|---|---|---|
| 1 Constants, hoists, shared result type | none | Luna xhigh |
| 2 Protocol seam | 1 | Astra medium |
| 3 Per-item sources | 1 | Luna xhigh |
| 4 Scoped caches | none | Astra medium |
| 5 Briefing and loop-input seams | 2 | Luna xhigh |
| 6 Rigor core | 1, and the lint decision above | Astra medium |
| 7 Rigor prompt | 1 (interface from 6) | Opus high |
| 8 RigorProtocol | 2, 6, 7 | Astra medium |
| 9 Manifest, scoring split, spend owner | 1 | Astra medium |
| 10a Briefing snapshot | 4, 5, 9 | Astra medium |
| 10b Session and trace | 2, 8, 9, 10a | Astra medium |
| 10c Runner, estimate, CLI, end-to-end test | 10b | Astra medium |
| 11 Report | 9, 10a | Astra medium |
| 12 Docs, gates, dry run | all | Luna xhigh |

Waves: 1; then 2, 3, 4, 9 together (6 and 7 may start with them, since they read only Task 1's types and the interfaces written here); then 5, 8, 10a; then 10b and 11; then 10c; then 12. Within a wave no two tasks write the same file: `types.py` belongs to Task 1 then Task 2, `constants.py` to Task 1, `experiments/research_protocol.py` to 10a then one line from 11, `backtest/cli.py` to 10c.


## Amendment, 2026-12-19: what was built differs from this plan

The plan above is kept as written; these changes were made during the build and the runs, each for the reason given.

- **Researcher model.** The full runs used Sonnet 5.5 (`--model sonnet`), first at medium effort (27 questions, `scratch/backtest_runs/research_protocol_bench_sonnet`) and then at high effort (25 questions, `research_protocol_bench_sonnet_high`). Haiku ran only the smokes. Medium effort is below Sonnet's default and the simple arm barely researched, so the high-effort run is the primary read.
- **Briefings.** The arms read the archived production research for each question (provider sections only, production's agentic output stripped, a gathering-date line added) instead of a live-gathered briefing, so the briefing costs nothing and matches what production saw. The live-gather path was removed; an open-window watcher would need its own task.
- **Leak control.** No question may expose a forecast of itself to the researcher. A source and line filter runs on the archived briefing, a reviewer agent then records further redactions in `redaction_review.json` bound to the reviewed input (`live-redact`), and `live-run` refuses an unreviewed or changed briefing. A loop leak gate screens every external tool result, and `live-leak-audit` (deterministic, plus an optional paid model pass) writes `confirmed_leaks.json`, whose questions are excluded from scoring.
- **Spend options.** `--max-usd-per-question` (required) reserves and caps spend per question, replacing admission against a theoretical maximum; `--exclude-tools` drops tools such as `search_news` while AskNews is out of credits; `--calibrate-from` reprices an earlier run at another model's rates.
- **Report.** Paired accuracy uses the repository's hierarchical Bayesian paired model (`performance_analysis/paired_comparison.compare_paired`) with a bootstrap cross-check, replacing the bootstrap-only rule above. A forecast-divergence table reads the arms before resolution.
- **Production edits.** Fixes found with the bench changed production research code, so some agentic tests were edited, contrary to the "pass unedited" constraint: the research brief no longer carries the forecasting template's final-answer instructions, the peer-transcript redactor removes prose estimates, AskNews out-of-credits returns an error status, search titles render on one line, extra pre-forecast keys are dropped, and tool failures are contained and reported in run status. These are a config-era boundary (backlog task-102).
- **Rigor closing turn.** Rigor ends research with a text turn after `conclude`, so its forecast continuation starts a fresh turn with reasoning, as simple's does.
- **Scoring** moved to backlog task-103.
