---
id: TASK-93
title: Preserve declared tail probabilities in private forecasts and paired scoring
status: Done
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 19:40'
labels:
  - analysis
  - numeric
  - research
dependencies: []
priority: high
type: bug
ordinal: 121000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. Offline reproduction in scripts/score_ghosts.py:349–365 with identical percentile pairs, upper-tail resolution and upper mass changing from 1% to 4% returned a zero numeric delta. numeric_log_score on the two distributions gives −80.47190 and −11.15718, a gain of 69.31472 points. This is a synthetic regression case, not an estimate of live performance.

metaculus_bot/research/agentic/loop.py:271 drops both optional tail fields on numeric and date estimates. Expose them in agentic/tool_schemas.py:30 and retain them in GHOST_PRE_JSON. _pre_raw_value and _raw_forecast_log_score reduce the pair to percentiles. Recover the continuation's declaration from matching NUMERIC_STATED_TAIL records emitted by metaculus_bot/forecaster_runners.py:670 or an equally unambiguous raw record. MEMBER_FORECAST.oor_low and oor_high describe the constructed distribution and may differ from stated values. Preserve the raw comparison on both sides and reuse production tail validation, distribution building and scoring. Update readers and telemetry documentation together.

The synthetic pair also reached join_and_score with one matched question and mean_delta 0.0. Follow _score_numeric through metaculus_bot/performance_analysis/ghosts.py and compare with the stated-tail path in metaculus_bot/performance_analysis/member_replay.py:146 before adding any scoring logic.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Pass a scripted private forecast and continuation through real marker emission, harvesting, pairing and summary. Recover the independently scored gain, reverse its sign when swapped and get zero for unchanged declarations. Keep private estimates out of peer inputs.
- [x] #2 Cover both bounds, in-range outcomes, dates on the epoch axis, closed bounds, invalid or missing declarations, and values that require clamping. Match by question, run, member and bound without crossing attempts. Avoid silently attributing another member's tails.
- [x] #3 Keep historical percentile-only records readable and distinguish incomplete historical coverage from measured zero change. Preserve per-bin, binary and multiple-choice scoring, unmatched and fallback counts, and check any other numeric scorer that consumes the same payload. No rerun of paid forecasts is needed.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Private estimates and continuation markers carry raw numeric and date tails. Replay uses production validation and distribution building. Missing historical coverage is reported separately. tests/test_score_ghosts.py recovers the synthetic gain of 69.31472 points, its negative on reversal and zero on unchanged declarations, through the telemetry parser.
<!-- SECTION:FINAL_SUMMARY:END -->
