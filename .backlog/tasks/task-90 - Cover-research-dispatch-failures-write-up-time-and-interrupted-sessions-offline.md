---
id: TASK-90
title: >-
  Cover research dispatch failures, write-up time and interrupted sessions
  offline
status: To Do
assignee: []
created_date: '2026-12-12 18:20'
labels:
  - research
  - code-quality
dependencies: []
priority: medium
type: task
ordinal: 118000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. Exercise metaculus_bot/research/agentic/loop.py:96–152 and loop_state.py:148 from the research loop. tests/test_research_session.py:105 exhausts tool count, and its failed searches at line 140 are handler errors followed by a length stop. Neither establishes how the driver behaves after a model error or when only time is scarce. Continuation Python tests exercise another dispatch path.

Use scripted responses, an injected clock and bounded synchronization. The existing ready.wait at line 113 already runs inside the tool timeout. Ensure the parallelism test fails directly if the two calls do not overlap, even if a handler timeout is converted to a tool result.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Trigger a handler timeout, invalid keyword arguments and malformed arguments. Verify completion of each tool call ID, failure status, successful siblings and ability to continue.
- [ ] #2 With steps and calls left, cross only the write-up time threshold. Verify no new research starts, rejected calls receive results and a report is still accepted. Exercise the other side of the threshold.
- [ ] #3 Raise a driver error after a completed tool exchange and verify transcript, continuation, error telemetry and no fallback driver. Contrast with a first-call failure that is eligible for fallback.
<!-- AC:END -->
