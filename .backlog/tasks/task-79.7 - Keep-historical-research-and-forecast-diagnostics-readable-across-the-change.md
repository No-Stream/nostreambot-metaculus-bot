---
id: TASK-79.7
title: Keep historical research and forecast diagnostics readable across the change
status: Done
assignee: []
created_date: '2026-12-12 05:31'
updated_date: '2026-12-12 06:11'
labels:
  - analysis
  - ops
  - backtest
dependencies:
  - TASK-79.6
parent_task_id: TASK-79
priority: high
type: task
ordinal: 102000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep old markers and meanings intact. Register new events in scripts/telemetry/markers.py and update the telemetry guide, trace review, research tagging, section removal backtests and comment trimming. Preserve the research heading and old pending-lead markers where historical readers require them. Remove the obsolete finding writer without making old artifacts depend on a live research session.

Separate normal zero-call completion, stopping after investigation, interruption, refusal and actual failure. Keep cost, cache use, elapsed time, tool activity, fallbacks, surviving members and publication outcomes inspectable. Keep emitting GHOST_PRE_JSON for parsed private initial forecasts and compare to the continuation. Task 61 retains analysis of already collected pairs, including the historical scoring routes in scripts/score_ghosts.py. Record configuration changes at their own merge-to-main committer timestamps. The roster merge in PR #93 predates this redesign and must remain distinguishable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Old structured artifacts, free-form sessions and partial sessions render and replay correctly. Missing measurements remain absent. A missing pre-research estimate never becomes a zero or a fabricated forecast.
- [x] #2 A historical paired dry run remains scoreable and the new path does not edit earlier messages to hide a dry run. Trace review and offline tools can distinguish research attempts, completed reports and publication.
- [x] #3 New telemetry is registered, documented and tested against actual emitted records. Preserve historical marker spellings, platform identity, ID mapping and source classes. Document the merge-time era update.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
make score_ghosts counts private estimate coverage per driver across all recorded attempts. The pipeline test reads emitted markers and scores an actual scripted pair. Historical scoring and continuous date inputs are covered in test_score_ghosts. Add this release to performance_analysis/eras.py and its git boundary test using the committer time of the merge to main. PR #93 has its own earlier boundary.
<!-- SECTION:NOTES:END -->
