---
id: TASK-96
title: >-
  Verify the nonpublishing probe captures the evidence needed for a single
  manual review
status: Done
assignee: []
created_date: '2026-12-12 18:23'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - ops
  - cost
dependencies: []
priority: medium
type: task
ordinal: 124000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. scripts/probes/agent_forecaster_probe.py:173–213 holds loop results in memory and records usage. Lines 255–326 reconstruct the peer transcript, save a private forecast status and write the comment and summary. Those outputs alone do not establish the complete research conversation, the actual private estimate or the inputs delivered to each peer. build_forecaster does not supply the optional research sink. Close these gaps offline before considering a paid run so inspection will not require repeating it.

Reuse available private archive and capture paths. Keep raw conversation, private declarations and actual peer inputs in ignored local output only, separate from public comments and peer-visible text. Preserve per-question timing, continuation cache reads and writes, role costs, and results when the next question fails. Compare the value of evidence, calculations and corrections with the cost of longer conversations. This is a diagnostic, separate from TASK-80's paired evaluation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run scripted end-to-end cases through probe persistence with network blocked. Reopen the output and trace a private estimate and revision, completed and failed tools, actual peer inputs and continuation usage. Verify peers and public output do not receive the private call.
- [x] #2 Keep publishing disabled and the existing per-run approval requirement. No live call is authorized. Only after fresh explicit approval, recheck availability of posts 46923 and 46932 and confirm the cost estimate. The proposed $6 threshold is checked between questions and cannot cap the final call. Do not retry automatically.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The mocked pipeline saves private research, member requests and the research archive separately from peer and comment output. The default scratch_agent_probe directory is ignored locally and outside the shared scratch symlink. tests/test_agent_forecaster_probe.py covers evidence recovery, threshold equality and preserving completed results. No paid probe ran. Any live review requires fresh approval.
<!-- SECTION:FINAL_SUMMARY:END -->
