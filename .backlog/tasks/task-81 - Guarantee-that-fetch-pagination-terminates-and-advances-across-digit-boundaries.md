---
id: TASK-81
title: >-
  Guarantee that fetch pagination terminates and advances across digit
  boundaries
status: Done
assignee: []
created_date: '2026-12-12 18:18'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - timing
dependencies: []
priority: high
type: bug
ordinal: 109000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. In metaculus_bot/research/agentic/tools.py:104, the marker prints the next offset twice. On 20,000 characters, _slice_fetch_window(text, 2069) with the default 8,000 character limit alternates between 10,000 and 9,998. Neither marker length stabilizes. I interrupted both that call and _render_fetch_outcome with method plain, no links, no workspace and start_char 2619 (7,450 character body budget) with a 150 ms process alarm. The synchronous loop prevents asyncio from enforcing any deadline.

Reserve marker space once from an upper bound on the end offset. Compute the actual end once, then render the marker with that offset. Account for links, file metadata and image leads before slicing. When even one character plus a marker cannot fit, return a bounded explicit outcome without advertising the same offset.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use an isolated, time-bounded regression so the original hang fails promptly. Exercise the two reproductions, neighboring offsets and another power of ten.
- [x] #2 Following every advertised offset reconstructs the original text in order with no gaps or overlaps. Every truncated page with a continuation advances and fits the rendered budget. Check the last page, past-end requests and exhausted body space.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fetch computes one conservative offset and budgets the result against the bound file path, links and image leads. The signal-bounded tests in tests/test_fetch_pagination.py reproduce both hangs, cross digit boundaries and reconstruct the supplied text.
<!-- SECTION:FINAL_SUMMARY:END -->
