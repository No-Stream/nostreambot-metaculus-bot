# Research protocol bench: simple researcher vs restored rigor protocol

Design, 2026-12-18, revised the same day after one Opus and one Astra review. Branch
`bench-bitter-vs-simple-research`. Relates to backlog task-80.1, which planned a full old-checkout vs new-checkout
comparison; this bench instead holds the new harness fixed and varies only the research protocol.

## Why

The research loop was simplified on 2026-12-13 (`ec8c454a`, PR #94, backlog task-79): the mandatory plan,
the finding bank with code-owned evidence and the conclude gate were removed, and the researcher now finishes with
an ordinary prose report. The same merge fixed real infrastructure failures (downloads that never reached Python,
cache eviction, interruption handling). The operator wants a loose first read on whether the removed rigor was
helping, separated from those infrastructure fixes: the new harness with the old prompting and enforcement
restored, against the new harness as it ships. Expected caveat: the simpler protocol may gain more from stronger
models than Haiku shows.

## Goals, non-goals, anti-goals

- Goal: paired, non-publishing forecasts from both arms on the same 28 questions, scored when they resolve, plus
  process measures read on the day of the run (cost, time, tool calls, fetches, gate rejections, failures).
- Goal: the rigor arm is the best version of the Dec 11 protocol, with its measured false rejections fixed and
  nothing else changed.
- Non-goal: deciding the production protocol from this bench. Non-goal: the Astra/Sol peer panel (but see
  "Peer inputs" below).
- Anti-goal: a second production research loop. The rigor protocol is experiment-only code, deleted or parked
  after the bench. Anti-goal: any publish, any workflow dispatch, any spend without per-run approval.

## Arms

Both arms run current main's harness: workspace from the first provider, downloads independent of text extraction,
`run_python` over workspace files, large-output paging, plots, fetch and redirect fixes, interruption handling,
the same external tool set, the same budgets and the same forecast continuation.

**simple**: production protocol unchanged (`metaculus_bot/research/agentic/driver_prompt.py` on main), including
`private_forecast` and "research ends at the first message without tool calls".

**rigor**: restores what ran at `219bb4db` (Dec 11). Old modules are read with `git show 219bb4db:<path>`.

| Piece | Dec 11 behaviour, restored |
|---|---|
| System prompt | The Dec 11 driver prompt, edited only where it names a mechanism that no longer exists. |
| `set_research_plan` gate | No external tool until a plan is registered: pre-research forecast, sensitive assumptions, ranked gaps. A plan with valid gaps is accepted even if its forecast block fails to parse. Two rejections, then the loop continues unplanned. Replaces `private_forecast` in this arm. |
| Numbered evidence passages | Each tool result carries numbered passages; code owns them. `record_findings` cites `evidence_refs`; code copies the passage text, source URL and retrieval method into the finding, and rejects a typed `quote`, `retrieved_how` or `verification_tier` (old `loop.py:125-160`). This is how Dec 11 kept evidence from being invented: the researcher could not type a quote at all. |
| Computed evidence | A `run_python` result yields a citable passage only when it succeeded and declared workspace input files; it is tagged as computed and keeps the input file's source (old `python_tool.py:107-124`). |
| Detachment check | Rejects likelihood language in the finding's `claim`; `quote` and `derivation` are exempt (old `artifact.py:44-61`). |
| `conclude` gate | Gap accounting for every planned gap, at least one external call per gap, fetch floor (two distinct successful fetches or reads). Two rejections, then accepted. |
| Call admission | `record_findings` and `conclude` are admitted after the deadline and past the call cap; they count toward `telemetry.tool_calls` as on Dec 11 (old `dispatch.py:200-218`). |
| Ending | A turn with no tool calls gets one nudge ("call conclude or use tools") before research ends. |
| Continuation | The forecast continues the raw research conversation, as Dec 11 did (old `loop.py:644-657`). The rendered findings are archived, never injected. |

**Fixes to Dec 11, and nothing else.** `scratch/residual_2026-12-11/dissent/harness/rejections.csv` holds 17
rejections: 11 from the evidence cap, 6 from the detachment check.
- Evidence cap: the 3,000-character limit applied per finding, to the sum of the passages it cited; 11 rejections
  were good findings citing long passages (4 of them computed tables). The cap is removed. Each passage stays
  bounded by the passage size limit.
- Detachment check: all 6 hits were in `claim`. Three were likelihood words the claim quoted from a source
  (USBR's "Most Probable" scenario, an analyst's "will likely"). Text inside quotation marks in `claim` is now
  exempt; the other three, unquoted paraphrase, are what the check exists to catch and stay rejected.

Rejected alternative (first draft of this doc): drop numbered passages and match retyped quotes against tool
output with the legacy matcher. That protocol never ran (the matcher had no callers at `219bb4db` and was
warn-only before Oct 13), and matching a quote and a URL separately lets a quote from one source be attributed
to another.

## Held fixed

- Researcher and forecaster: Haiku 5.5 researches, then forecasts in the same conversation (loop-only). Effort low
  for the smoke, high for the bench. No fallback driver, and the continuation's retry-as-plain-forecast is off.
  A failed session is a missing forecast for that arm, recorded with its cause.
- Briefing: providers run once per question, as of the run date. The briefing snapshot is the research text plus
  the workspace files, their source mappings and images. AskNews is assumed dry (task-62), the same for both arms.
- Isolation: both arms of a question run at the same time in the same process, each with its own copy of the
  workspace, its own Python interpreter and fresh fetch and document caches, so neither arm inherits the other's
  pages or computations. Cache hits are logged per arm.
- Budgets: production wall deadline, tool-call and step caps in both arms.

## Questions

28 FutureEval fall 2026 questions the bot forecast, closed but unresolved, resolving 2026-12-28 to 2027-01-01:
5 multiple choice, 7 numeric, 3 discrete, 13 binary. Screened out: any same-quantity market in the production
snapshot (re-screened after the reviews found the first screen skipped the older ten-column snapshot table,
which dropped four numeric and MC questions), any non-bot Metaculus question on the same quantity (Metaculus Cup
mirrors), any Polymarket or Manifold analog found by direct search, outcomes already public. No non-binary
replacement survived the screen, so two binary reserves filled in. List, reasons and scripts:
`scratch/research_harness_bench_2026-12/selection.json`. Run by about 2026-12-21; each day of delay turns more
questions into nowcasts.

At run time each question's fresh market snapshot is checked again; a question that now shows a same-quantity
market stops after its briefing and before its sessions (see "Leak control", item 2).

## Execution

On the shared backtest framework. Its round runner assumes one deterministic message list per call: it rebuilds
requests on every validation pass, under the archive-time clock, prices one completion for spend admission, and
scores as soon as a reply arrives (`backtest/runner.py:98-108, 342, 381, 498-529`); the manifest rejects rows
without a resolution (`backtest/manifest.py:189-204`). A live research session fits none of that, so:

- Prospective manifest rows: a row may have a null resolution. A refresh step writes resolutions in later; rows
  wait at `reply_received` and `rescore_pending` scores them. Question bounds, options and the research date
  are frozen at run time.
- A live runner module in `metaculus_bot/backtest/` runs each question's briefing and both arm sessions and
  writes `CallRow`s into the same run directory, reusing the run lock, resume, spend ledger, `score_reply` and
  the report. It does not go through the round runner.
- Production wiring is shared, not copied: the setup in `run_gap_fill_v2` (prompt, brief, tools, images) is
  factored out so production and the bench call the same function. The bench calls `run_agentic_loop` with a
  protocol parameter and the driver config, and builds `ContinuationForecaster` itself (today
  `forecaster.py:228-233` allows only an Opus driver to continue). Errors raise; no broad catch turns a bug into a
  missing forecast.
- Spend accounting covers every completion in a session, tool-side LLM calls (page digests), paid document reads
  and the briefing providers, charged once per question. The plan estimate is quoted before each approval.
- Peer inputs: each arm's peer-input snapshot (what Astra and Sol would read) is saved, so the peer panel can be
  replayed on these sessions later without new research.

## Measurement

On the day of the run: completion and failure rates per arm, with causes (deadline, gate exhaustion, error),
cost, wall time, tool calls, distinct fetches, plan and conclude rejections, findings recorded. These are the
solid part of a 28-question read.

At resolution: the paired difference, rigor minus simple, in peer-scaled log score (`backtest/metrics.py`), with
a bootstrap interval, the median and the per-question swings; wins, losses and ties by question type; paired
Brier on binary. Both arms' pre-research forecasts are parsed and scored too, so each arm's research gain (after
minus before) can be compared, which removes question difficulty. Sensitivity reads: a failed session replaced by
that arm's pre-research forecast; questions flagged for a fresh market or largely settled by data at run time
(for example 47078, whose CVE window ends Dec 21) excluded.


## Leak control (added 2026-12-19 after the smoke run)

The smoke run showed forecasts of the bench questions reaching the researcher: closed FutureEval pages show the bots' aggregate, both search providers quoted it because the production prompt asks them for outside crowd odds, Exa returned the question's own Metaculus page and another bot's public page for the same question, and 47085's fresh market snapshot had a same-quantity market. Two independent design consults (scratch/research_harness_bench_2026-12/leak_design_opus.md and leak_design_astra.md) informed this section. The operator's requirement: the researcher must not be able to reach any other forecast of the question, from a crowd, a bot or a market on the same quantity.

Approaches considered. A host blocklist (the first fix) misses mirrors and other bots' pages. Provider-level domain exclusion is unavailable for the two providers that leaked (OpenRouter's OpenAI search ignores exclusions; Gemini's AI Studio API does not support them). An inline LLM classifier on every tool result adds latency to every call and cannot see what providers read. Replacing the questions with unpublished questions and a reviewed closed evidence collection (the Astra consult's recommendation) removes the leak most completely but stops measuring open-web research, which is what the two protocols differ on, and needs authored questions and self-adjudication; it stays the fallback if the audit below finds more than a few contaminated questions. Chosen: remove the cause, gate every outside text on the question's identity, stop questions that fail the market screen at run time, and audit every delivered text afterwards with a pre-registered exclusion rule.

1. Cause. The bench builds briefings with the providers' outside-crowd-odds request removed (a constructor option on the research orchestrator; production default unchanged). Not `is_benchmarking`, which would blank the market and resolution-source providers.
2. Eligibility at run time. A question whose fresh market snapshot has any same-quantity row stops after its briefing and before its sessions, with an excluded row naming the market. This applies the selection screen's own rule; false positives cost a question, never a contaminated pair.
3. One gate, keyed on the question (`metaculus_bot/backtest/live/leak_gate.py`, replacing `search.py` and `briefing.py:_exclude_metaculus_lines`). Rules: a URL rule (the URL, including URLs embedded in archive or proxy URLs, is on a forecasting-site list: Metaculus, Mantic competitions, metaforecast, Good Judgment and GJOpen, INFER, known tournament-bot sites); a title rule (a result or page restates the question: two or more six-word shingles of the normalised title); an attribution rule per line (forecasting-platform names, "community forecast/prediction/estimate/median", a number followed by "forecasters", crowd estimate or odds, forecasting agent or bot, "Submitted p50", "Latest estimate"). Market venues are not in these rules: related markets stay visible as in production, and a same-quantity market reached in the loop is caught by the audit. Actions: a search or news result, fetched page or document answer that hits the URL or title rule is removed whole (pages refused, their saved file removed from the arm workspace); elsewhere lines hitting the attribution rule are removed. The gate covers every tool that returns outside content in both arms, the continuation's Python output, the briefing text, and every text file copied into the arm workspace. A briefing provider whose cited sources include a URL- or title-rule page is dropped from the briefing whole, since its text may be shaped by what it read. Every drop is logged (rule, location, text) and counted per arm.
4. Audit before resolution (free `live-leak-audit` subcommand plus a cheap LLM pass). The deterministic rules re-run over everything delivered (a hit means a path skipped the gate, a wiring bug that fails loudly); the researcher's own text is scanned for crowd or platform language; an LLM pass (Haiku, low effort, cents for the bench) asks of every delivered unit whether it states a forecast, probability or market price for this question or an equivalent. Every positive is read by hand.
5. Analysis rule, fixed before resolution. A confirmed leak excludes the whole question pair (never one arm, since exposure differs by arm). Sensitivity reads: including contaminated pairs; dropping questions whose provider sources included a forecasting page.

Residual risk: a forecast stated with no title, platform or forecasting vocabulary (caught afterwards by the LLM audit, costing a pair); influence through images (gated by URL only); a provider shaped by a forecast it read but did not cite.


## Briefing from logged production research (added 2026-12-19, operator decision)

The live briefing providers (native search, Gemini grounded search) run their own web searches that the bench cannot see, so on closed questions they can read the now-visible community prediction and be shaped by it even when nothing is quoted. Instead, the bench briefing is the production briefing logged for each question in `backtests/research_archive/by_qid/<qid>.jsonl`: the same providers, gathered while the question was open and its community prediction hidden, at no cost. Choices:

- Use the latest archived record with research text. Keep only the provider sections (AskNews, native search, Gemini, prediction market snapshot, resolution source snapshot); drop production's own research loop output (the "Targeted Gap-Fill (second pass)" and "Agentic Research Findings" sections) so neither arm starts from production's research.
- Label the briefing with its gathering date; the arms research live on the run date. Saved resolution files and images were not archived; the arms fetch pages live if needed.
- Redaction before any spend: the question-keyed leak gate runs over the briefing (logged drops), then a reviewer agent (Luna or Haiku, subscription) reads each briefing in full and records any further lines to remove in a reviewed redaction file per question. The runner refuses a question without a reviewed redaction file.
- Market flags come from the archived snapshot (what selection screened); a same-quantity market reached live in the loop is caught by the audit.
- The researcher model is a run option (`--model`); the full run is planned on Sonnet 5.5 at medium effort, after a Haiku smoke of this pipeline.
- The live-gather briefing path was removed during the build (2026-12-19); an open-window watcher would need its own task.

## Spend and approvals

Nothing here authorizes a call. Sequence, each with its own approval and a quoted price:
1. Smoke: one question, both arms, Haiku low.
2. Bench: 28 questions, both arms, Haiku high.
3. Any expansion (more questions, stronger researcher, an A/A repeat of one arm on a few questions for a noise
   floor, peer replay) after reading the bench.

## Left to the builder

- How tool results become numbered passages on current main (`ToolOutcome` has no passages field today); port
  the Dec 11 adapters for the current tools.
- The protocol seam in `run_agentic_loop`: tools offered, call admission, ending rule, budget wording, and the
  interrupted-report path (`loop.py:408-415`) all differ by protocol.
- How fetch and document caches are scoped per arm.

## Limitations

28 paired questions show process differences reliably but only a large accuracy difference: the 95% interval on
the mean paired difference is about plus or minus 0.37 paired standard deviations, and nothing by question type
beyond description. One draw per arm per question. No peer panel forecasts, so the bench tests only whether the
protocol helps the researcher's own forecast; in production the curated findings would also reach Astra and Sol.
A failed or gate-exhausted session is more likely in the rigor arm on Haiku. Questions are researched after their
production window, closer to resolution than the bot saw them. Market screening covers Polymarket, Manifold,
Kalshi and PredictIt (through the production snapshot) and Metaculus, not Good Judgment Open or INFER.
