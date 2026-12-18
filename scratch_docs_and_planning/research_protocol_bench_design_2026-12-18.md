# Research protocol bench: simple researcher vs restored rigor protocol

Design, 2026-12-18. Branch `bench-bitter-vs-simple-research`. Approved in conversation; this file writes it down.
Relates to backlog task-80.1, which planned a full old-checkout vs new-checkout comparison; this bench
instead holds the new harness fixed and varies only the research protocol.

## Why

The research loop was simplified on 2026-12-13 (`ec8c454a`, PR #94, backlog task-79): the mandatory plan,
the finding bank with evidence checks and the conclude gate were removed, and the researcher now finishes with
an ordinary prose report. The same merge fixed real infrastructure failures (downloads that never reached Python,
cache eviction, interruption handling). The operator wants a loose first read on whether the removed rigor was
helping, separated from those infrastructure fixes: the new harness with the old prompting and enforcement
restored, against the new harness as it ships. Expected caveat: the simpler protocol may gain more from stronger
models than Haiku shows.

## Goals, non-goals, anti-goals

- Goal: paired, non-publishing forecasts from both arms on the same 30 questions, scored when they resolve, plus
  process measures (cost, time, tool calls, fetches, rejected findings, movement from the pre-research forecast).
- Goal: the rigor arm is the best version of the Dec 11 protocol, with its measured false rejections fixed.
- Non-goal: deciding the production protocol from 30 questions. Non-goal: the Astra/Sol peer panel.
- Anti-goal: a second production research loop. The rigor protocol is experiment-only code, deleted or parked
  after the bench. Anti-goal: any publish, any workflow dispatch, any spend without per-run approval.

## Arms

Both arms run current main's harness: workspace from the first provider, downloads independent of text extraction,
`run_python` over workspace files, large-output paging, plots, fetch and redirect fixes, interruption handling,
the same tool set, the same budgets, the private pre-research forecast and the same forecast continuation.

**simple**: production protocol unchanged (`metaculus_bot/research/agentic/driver_prompt.py` on main).

**rigor**: restores from `219bb4db` (Dec 11):

| Piece | Behaviour |
|---|---|
| System prompt | The Dec 11 driver prompt: fill/verify/resolution/timing/base-rate/catalyst targets, per-type defaults, compute-from-primary-data, deliver-computed-table, derivation rules, findings rules, source tiers, verbatim units, implausibility check, no forecast during research. Edited only where it names a mechanism that changed (evidence references become quotes, see below). |
| `set_research_plan` gate | No external tool until the plan is registered: pre-research forecast (STRUCTURED FORECAST block), 3 to 5 sensitive assumptions, up to 4 ranked gaps. Two rejections, then the loop continues unplanned, as before. The pre-research forecast lives here instead of `private_forecast`. |
| `record_findings` | One claim per finding, with source URL, date, verbatim quote, optional derivation, discrepancy flag, replaces_finding_id, pending leads. Rejected with a reason when the quote does not appear in a tool result from this run (normalized match, the legacy matcher in `219bb4db:provenance.py`) or the URL was never seen. Verification tier stamped from the retrieval method. |
| Detachment check | Rejects likelihood language in the researcher's own claim text. |
| `conclude` gate | Gap accounting for every planned gap, at least one external call per gap, fetch floor (two fetches or reads, or the top gaps cite one). Two rejections, then accepted; the deadline exempts it. |
| Report | The rendered findings (corrections first, pending leads) are the research report the continuation and the archive see. |

Improvements over Dec 11, from `scratch/residual_2026-12-11/dissent/harness/rejections.csv` (17 rejections):
12 hit the 3,000-character total evidence cap, mostly good computed tables; 5 hit the banned-word check, every one
on words quoted from the source ("will likely", "highly unlikely", the USBR "Most Probable" scenario title).
- No total evidence cap.
- The detachment check runs on the researcher's claim and derivation only, never on quoted source text.
- Quotes match against every tool result including `run_python` output, so a computed table is citable with no
  declared inputs. Numbered evidence references (removed with task-79.5 at the adapter level) are not rebuilt.

## Held fixed

- Researcher and forecaster: Haiku 5.5 researches, then forecasts in the same conversation (loop-only). Effort low
  for the smoke, high for the bench. The production fallback driver is off in both arms; a failed session is a
  missing forecast for that arm, reported, never scored as zero.
- Briefing: providers run once per question, as of the run date, and both arms receive the identical bundle.
  AskNews is assumed dry (task-62); the same for both arms.
- Arm order randomized within question; both arms run close together.
- Budgets: production wall deadline, tool-call and step caps in both arms.

## Questions

30 FutureEval fall 2026 questions the bot forecast, closed but unresolved, resolving 2026-12-28 to 2027-01-01:
6 multiple choice, 10 numeric, 3 discrete, 11 binary. Screened out: any matched same-quantity market in the
production snapshot, any non-bot Metaculus question on the same quantity (Metaculus Cup mirrors), any
Polymarket or Manifold analog found by direct search, outcomes already public. List, reasons and scripts:
`scratch/research_harness_bench_2026-12/selection.json`. Run by about 2026-12-21; each day of delay turns more
questions into nowcasts.

## Execution

On the shared backtest framework (memory: backtests run as arms on shared code, never a one-off harness). The
current `Arm` builds one message list for one model call; this bench needs an arm kind whose executor runs a
live research session and its continuation and returns the forecast reply, cost and telemetry as a `CallRow`.
Add that to the framework, reusing the run directory, spend budget, resume and report. The shared briefing is a
per-question input stored in the run directory and reused by both arms. Scoring uses the framework's paired
report once the manifest picks up the resolutions (log score, Brier for binary, paired differences by type).

The live executor reuses the production entry points (`run_gap_fill_v2`-level wiring, `run_agentic_loop`, the
continuation forecaster) with a protocol parameter and a driver model override, instead of copying them.

## Spend and approvals

Nothing here authorizes a call. Sequence, each with its own approval and a quoted price:
1. Smoke: one question, both arms, Haiku low.
2. Bench: 30 questions, both arms, Haiku high.
3. Any expansion (more questions, stronger researcher) after reading the bench.

## Left to the builder

- The exact seam in `run_agentic_loop` for protocol-specific tools, completion and system prompt.
- How the live arm kind fits `runner.py` round planning and `CallRow` (verify before building; report misfits).
- Whether the rendered findings enter the continuation as a tool result or as the final assistant message.

## Limitations

30 paired questions detect only a large difference. Questions are researched after their production window,
closer to resolution than the bot saw them. Market screening covers Polymarket, Manifold, Kalshi and PredictIt
(through the production snapshot) and Metaculus, not Good Judgment Open or INFER.
