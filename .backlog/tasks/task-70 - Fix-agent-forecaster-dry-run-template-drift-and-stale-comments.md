---
id: TASK-70
title: Fix agent-forecaster dry-run template drift and stale comments
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
updated_date: '2026-12-06 03:17'
labels:
  - mantic
  - prompts
  - code-quality
dependencies: []
references:
  - scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md
priority: medium
type: bug
ordinal: 86000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix two small dry-run template drifts in `metaculus_bot/research/agentic/driver_prompt.py:_template_skeleton()` and clean up stale comments spotted during 2026-12-05 review:

1. `_template_skeleton()` does not check `elicit_per_bin(question)`, so on Mantic coarse-grid PMF questions Opus receives the percentile template for its turn-1 dry run and then switches to `pmf_prompt` at forecast time.
2. `_template_skeleton()` calls `bound_messages(question)` without `stated_tail_fields=True`, diverging from `metaculus_bot/forecaster_runners.py` (lines 383 and 445).
3. Clean up stale comments: `metaculus_bot/llm_configs.py:100` says `Medium matches the research loop` above `OPUS_FORECASTER` (actual effort is `high`); `metaculus_bot/research/sec_edgar.py:8` and `metaculus_bot/constants.py:627` say no fetch ladder calls EDGAR yet even though `metaculus_bot/research/known_api/wiring.py:82-83` dispatches it at rung 0.

Implementation plan: `scratch_docs_and_planning/agent_forecaster_fast_follow_plan_2026-12-05.md` (WI-4).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `_template_skeleton()` renders `pmf_prompt` for `elicit_per_bin` questions and passes `stated_tail_fields=True` to `bound_messages` for numeric and date questions
- [x] #2 Stale comments in `llm_configs.py`, `sec_edgar.py`, and `constants.py` match actual behavior
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-06, from the repo-docs refresh (commit 2a26aee5), more stale code text to fix with item 3: constants.py near line 557 still says 'concurrent with v1'; stacking_route.py logs 'routing to MEDIAN' though the fallback is the mean (check scripts/telemetry/markers.py first: if it is a marker, add a new spelling rather than renaming); GEMINI_OUTPUT_TOKEN_LIMIT is unused; code comments point to doc sections that no longer exist (score_ghosts.py 'Scoring the ghosts', research/targeted.py research.md 'v1 implementation notes', constants.py near line 55 'Cross-pollination bench models', trace_review 'Building the index' and 'Text traits', telemetry_markers.md lines ~282 and ~1456); TIME_BUDGET_FAST_PATH_THRESHOLD's derivation cites the removed v1 stages; docs/constants.md lacks GAP_FILL_IMAGE_MAX_PER_CALL and GAP_FILL_INITIAL_RESOLUTION_IMAGE_MAX.
<!-- SECTION:NOTES:END -->
