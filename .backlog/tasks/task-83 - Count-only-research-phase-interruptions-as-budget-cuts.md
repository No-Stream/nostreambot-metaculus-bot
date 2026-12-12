---
id: TASK-83
title: Count only research phase interruptions as budget cuts
status: Done
assignee: []
created_date: '2026-12-12 18:18'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - timing
  - ops
dependencies: []
priority: high
type: bug
ordinal: 111000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/gap_fill_stages.py:97 converts every deadline exit into a budget cut. Even when no phase budget exists, agentic_gap_fill.py:146 can apply the driver's own wall time. Both routes produce the same stop reason at agentic/loop.py:373. This can inflate degradation reporting.

Preserve the deadline exit for diagnostics. Pass the cause of interruption separately through the research result. Determine whether the effective wall was shortened by the phase remainder for the driver that actually ran. Include the outer cancellation consumed when the phase has expired. Keep the early margin cut and outer wait timeout. Do not extend any deadline.

Extend tests/test_agentic_gap_fill.py:623 to inspect research_budget_cut_count as well as gap_fill_v2_error_count. The latter alone misses the regression. metaculus_bot/degradation_counters.py:77 adds the former to the degradation total.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Test an absent, longer and equal phase allowance against the driver wall after accounting for margin. A normal driver timeout keeps completed work and records zero phase cuts.
- [x] #2 Test a shortened wall, exhausted phase before launch, actual outer timeout and consumed phase cancellation. Each records one cut in orchestrator accounting. Exercise the fallback driver's own limits and propagate unrelated cancellation.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The selected driver reports phase interruption independently of its exit reason. tests/test_agentic_gap_fill.py and tests/test_research_loop_fallback.py cover driver and phase limits, consumed cancellation and the budget-cut counter. tests/test_time_budget.py covers the outer cut.
<!-- SECTION:FINAL_SUMMARY:END -->
