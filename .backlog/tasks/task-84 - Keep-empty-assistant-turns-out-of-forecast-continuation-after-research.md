---
id: TASK-84
title: Keep empty assistant turns out of forecast continuation after research
status: Done
assignee: []
created_date: '2026-12-12 18:18'
updated_date: '2026-12-12 19:40'
labels:
  - research
dependencies: []
priority: medium
type: bug
ordinal: 112000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/loop.py:313–347 appends replay before checking for an empty stop. After a successful tool call, agentic_gap_fill.py:118 retains the session and loop.py:377 adds an interruption notice. The copied history can therefore contain a non-final assistant turn with no usable blocks. This is a request validity risk. No live provider rejection was tested.

At the replay boundary omit genuinely empty assistant turns before continuing. Keep tool exchanges, thinking blocks, private forecast handling, usage, stop reason and the interruption notice. Check equivalent empty responses on length or refusal exits. Avoid rewriting earlier history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Script a successful tool exchange followed by null, empty and whitespace-only replies. Inspect the outbound continuation request offline. It contains the completed exchange and interruption context with no contentless assistant message and no unnecessary fallback.
- [x] #2 Exercise tool-only and thinking-bearing messages, a first-turn empty reply and an ordinary report. Preserve valid blocks and existing fallback behavior.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The loop omits empty assistant turns and preserves tool and thinking blocks. tests/test_research_session.py inspects the outbound forecast messages after null, empty and whitespace replies. tests/test_research_loop_fallback.py exercises an empty first turn.
<!-- SECTION:FINAL_SUMMARY:END -->
