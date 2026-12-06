---
id: TASK-68
title: 'Agent forecaster fast-follow: forecast-time run_python and known_api files'
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
updated_date: '2026-12-06 03:34'
labels:
  - research
  - prompts
  - priced-lever
dependencies: []
references:
  - scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md
priority: high
type: feature
ordinal: 84000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow Opus to invoke `run_python` (bounded to 3-5 calls) during its forecast continuation turn instead of raising on any tool call, and materialize `fred_series`, `yahoo_history`, and first-pass `resolution_source` files inside `PythonWorkspace` so Opus can compute on them directly.

Why: today `_NO_FORECAST_DURING_RESEARCH_RULE` (`metaculus_bot/research/agentic/driver_prompt.py:59-65`) forbids computing probabilities or percentiles in Python during research, and `ContinuationForecaster.invoke` (`metaculus_bot/forecaster.py:144-145`) raises `ValueError` if Opus emits any tool call during the forecast turn. As a result, no forecaster can run a Monte Carlo, fit a Poisson/negative-binomial count model, extrapolate a hazard rate, or check percentile/tail consistency in Python. Meanwhile, `fred_series` and `yahoo_history` (`metaculus_bot/research/known_api/adapters.py`) return truncated markdown tables rather than CSV files in `PythonWorkspace`, first-pass `resolution_source` local files are not pre-mounted into `PythonWorkspace`, and `run_agentic_loop` (`metaculus_bot/research/agentic/loop.py:760-762`) cleans up its temp directory before `ContinuationForecaster` runs.

Keep `tools_json` identical on the continuation turn so Anthropic's prompt cache stays warm; reject non-`run_python` tool calls in code with a plain tool message instructing Opus to emit its forecast. Keep Astra and Sol single-call for this fast follow.

Implementation plan: `scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md` (WI-1 and WI-2).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opus continuation can call `run_python` up to a bounded cap while keeping `tools_json` unchanged for Anthropic prompt caching; non-Python tool calls return a plain tool error rather than failing the continuation
- [x] #2 `PythonWorkspace` temp directory stays alive through Opus continuation and is always cleaned up in a `finally` block (including timeout, fallback, and error exits)
- [ ] #3 `fred_series`, `yahoo_history`, and first-pass `resolution_source` cached files are written into `PythonWorkspace` with their `local_file` names surfaced to Opus
- [x] #4 `run_python` works without `input_files` during forecast-time modeling while preserving existing citation/provenance rules during research
<!-- AC:END -->
