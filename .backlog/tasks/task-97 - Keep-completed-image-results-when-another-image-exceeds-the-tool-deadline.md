---
id: TASK-97
title: Keep completed image results when another image exceeds the tool deadline
status: Done
assignee: []
created_date: '2026-12-12 18:23'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - timing
dependencies: []
priority: medium
type: bug
ordinal: 125000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/image_tools.py:31 awaits every image in one gather. agentic/tools.py:1042 uses GAP_FILL_FETCH_POLICY with a 90 second wall in fetch_ladder/policy.py:112, while the enclosing view_image handler has 70 seconds. One slow remote source can therefore discard a completed local plot and all successful siblings. This can also happen when a local image waits on a running Python job.

Keep the current outer time limits. Pass the available time to image work, collect finished outcomes in request order and report unfinished items individually. Preserve caller cancellation and the lifetime of parser slots. Coordinate with TASK-85 on lock scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use controlled asynchronous work with one completed image and one pending acquisition. Verify the successful view and its source reach the caller exactly once and the pending request is bounded. Cover all timed out and all successful cases.
- [x] #2 Exercise cancellation during normalization and confirm no slot is released before its worker ends. Keep the question deadline, tool limit and image count and pixel budgets intact.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The image batch reserves time within the dispatch limit to cancel outstanding work and returns completed views in request order. tests/test_image_tools.py covers partial, total and absent timeouts, per-image attribution, cancellation during normalization and the shared view budget.
<!-- SECTION:FINAL_SUMMARY:END -->
