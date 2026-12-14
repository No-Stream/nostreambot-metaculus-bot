---
id: TASK-91
title: >-
  Remove obsolete protocol references and consolidate research workspace
  ownership
status: Done
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - code-quality
dependencies: []
priority: low
type: chore
ordinal: 119000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/ladder_adapter.py:11, local_document.py:47 and metaculus_bot/constants.py:594 still describe removed verification tiers or a conclude tool. agentic/artifact.py contains only the historical pending-lead delimiters. Move those to metaculus_bot/comment/trimming.py and update tests/test_main_comment_output.py. Keep historical data readable.

Use research/workspace.py directly instead of python_tool.py:16–18 re-exports. Give ContinuationContext a single public ownership transfer operation for agentic/loop.py:394 and research/orchestrator.py:162. Check the actual stop paths in _finalize_loop_exit, then remove redundant inference from research/agentic_gap_fill.py:100. Update synthetic loop results to carry realistic stop reasons.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Historical comments trim correctly and marker spellings and stop meanings remain unchanged. Check normal, interrupted, failed and no-work sessions with the existing telemetry parser.
- [x] #2 Exercise standalone and orchestrator-owned workspaces with fallback, continuation and cancellation. The directory remains usable until its last owner releases it and cleanup is safe. Run import checks and type checks.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Workspace ownership transfers through ContinuationContext.take_workspace. Consumers use research.workspace directly. The loop supplies the stop reason and comment trimming owns the historical delimiters. Session, fallback, continuation and historical comment tests cover these paths.
<!-- SECTION:FINAL_SUMMARY:END -->
