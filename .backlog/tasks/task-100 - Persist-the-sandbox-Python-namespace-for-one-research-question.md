---
id: TASK-100
title: Persist the sandbox Python namespace for one research question
status: Done
assignee: []
created_date: '2026-12-13 02:23'
updated_date: '2026-12-13 02:54'
labels:
  - research
dependencies: []
priority: high
ordinal: 128000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Researcher attempted to use the preceding call’s variable and had to recover from NameError. Preserve live variables within a question through the continuing forecast. Keep files and limits and do not replay previous code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Real sandbox verifies persistent variables, isolation, resource limits, recovery and cleanup.
- [x] #2 Tool description and docs match runtime behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
One isolated interpreter per question survives the research handoff. Calls serialize, pause between cells and keep state on ordinary errors. Killing a worker resets variables while retaining files. Offline tests exercise the real interpreter, limits, cleanup and continuation.
<!-- SECTION:NOTES:END -->
