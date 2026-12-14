---
id: TASK-79.1
title: >-
  Share one bounded workspace from the first provider through forecast
  continuation
status: Done
assignee: []
created_date: '2026-12-12 05:30'
updated_date: '2026-12-12 06:11'
labels:
  - research
  - ops
dependencies: []
parent_task_id: TASK-79
priority: high
type: task
ordinal: 96000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Move workspace ownership out of the late research loop. Today metaculus_bot/research/agentic/loop.py:710 creates a temporary directory after providers run and tools.py:1277 materializes retained cache bodies. Start before providers fetch. Preserve the original inputs and a separate writable area for analysis. Give the researcher short stable paths, a first-turn inventory, source locations, available dates, sizes and installed analysis capabilities. A fresh response must never silently replace an earlier input.

Measure runner capacity under concurrent questions. Keep credentials, host files, publishing and direct network access out of Python. Verify actual process isolation before expanding file access. The optional namespace probe alone does not establish this. Preserve benchmark exclusions, platform separation and existing transport and spend controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An initial resolution download is usable at the first research turn and remains available after cache eviction and through the continuing member's forecast. Other questions cannot see it.
- [x] #2 A changed response at the same URL leaves both inputs usable under distinct names. No version comparison service is needed.
- [x] #3 Offline tests exercise process-tree limits, workspace exhaustion, cancellation, refusal, fallback, skipped research and normal cleanup. Each workspace survives until its final user finishes and is then released.
- [x] #4 Record measured resource allowances and how to reproduce the isolation checks on the runner. Keep resource settings out of the research protocol.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Workspace ownership starts in the research orchestrator. The continuation test removes cache entries before the first request, reads the provider file during forecasting and checks cleanup. See docs/agentic_gap_fill.md for the four concurrent processes and isolation checks.
<!-- SECTION:NOTES:END -->
