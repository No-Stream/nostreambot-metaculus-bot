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
market is flagged, not dropped, since both arms see it.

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
