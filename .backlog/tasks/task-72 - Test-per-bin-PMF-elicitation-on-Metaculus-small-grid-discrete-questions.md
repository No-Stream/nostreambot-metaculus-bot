---
id: TASK-72
title: Test per-bin PMF elicitation on Metaculus small-grid discrete questions
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
labels:
  - numeric
  - prompts
  - backtest
  - priced-lever
dependencies: []
priority: medium
type: feature
ordinal: 88000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`elicit_per_bin` (`metaculus_bot/numeric/config.py:103-135`) is currently gated strictly to `PLATFORM_MANTIC` (`<= 31` bins). Metaculus also publishes small-grid `DiscreteQuestion`s (event counts, seats, medals) that currently squeeze integer counts through 13 continuous percentiles (`P01..P99`), cluster-spread jitter, and PCHIP interpolation.

Run a cheap Batch-API `make backtest` experiment over the archived Metaculus small-grid `DiscreteQuestion` cohort (~93 archived discrete questions total; filter to `cdf_size - 1 <= 31`) comparing the existing `pmf_prompt` / `pmf_cdf` pipeline against the production 13-percentile PCHIP path. Reuses code already built and tested for Mantic.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Backtest experiment evaluates `pmf_prompt` + `pmf_cdf` against the production percentile path on archived Metaculus `DiscreteQuestion`s with `<= 31` bins
- [ ] #2 Decision recorded on whether to widen `PMF_ELICITATION_PLATFORMS` to include Metaculus
<!-- AC:END -->
