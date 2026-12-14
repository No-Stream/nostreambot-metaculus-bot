---
id: TASK-101
title: Replay the independent forecasters after inspecting a single research probe
status: Done
assignee: []
created_date: '2026-12-13 22:08'
updated_date: '2026-12-13 22:10'
labels:
  - research
  - ops
  - cost
dependencies: []
priority: high
type: feature
ordinal: 129000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The December 13 preflight found that the loop-only probe retained no actual peer requests. Freeze the production peer inputs at forecast time, keep diagnostics for failures and verify the staged run offline before a separately approved live check. The probe must never publish.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Save the peer-facing research, original question and time, chart and images separately from the private conversation, including when the final forecast fails.
- [x] #2 Replay only the independent peers, with fresh spend approval, and test request parity against production with mocked model calls.
- [x] #3 Preserve the original research archive with portable images, raw visible replies, continuation tool exchanges, costs and failure diagnostics.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The probe writes peer inputs before any peer requests are needed and replays them under the original prompt clock. Offline tests cover both rosters, question types, multimedia, a simulated week of clock drift, and preserving the snapshot, raw exchanges and spend on failure. Live checks still need separate approval.
<!-- SECTION:FINAL_SUMMARY:END -->
