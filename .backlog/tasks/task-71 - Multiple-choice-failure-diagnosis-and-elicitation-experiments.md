---
id: TASK-71
title: Multiple-choice failure diagnosis and elicitation experiments
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
labels:
  - analysis
  - prompts
  - backtest
  - priced-lever
dependencies: []
references:
  - .backlog/tasks/task-51 - Re-read-fall-MC-miscalibration-and-the-ghost-MC-lead-at-~30-fall-MC-questions.md
priority: high
type: feature
ordinal: 87000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Multiple choice is the clearest Fall 2026 weak spot: -4.0 spot peer on fall questions, CORP log miscalibration 0.118 > discrimination 0.068 (n=13; top option at 0.50-0.85 won only 4 of 9 vs ~0.66 mean forecast; see `TASK-51`), and the largest loser in the prompt-trim bench (`TASK-52` / `TASK-55`: -2.16 overall, -8.4 on count-MC).

Phase 1 (free offline diagnostic on archived fall + all-eras MC traces):
- Classify archived MC questions into ordinal/count-bucket MC (numeric intervals or counts) versus categorical/named-candidate MC (with and without an `Other` catch-all).
- Measure how much of the MC score deficit and MCB > DSC gap comes from count-MC versus categorical MC.
- Measure how often the resolving option had zero or thin coverage in the research bundle or transcript.
- Pair with `TASK-51` at ~30 resolved fall MC questions to verify whether top-option overconfidence (0.50-0.85 bucket) persists.

Phase 2 (cheap Batch-API `make backtest` on ~127 archived MC questions, only after Phase 1 confirms the failure mode):
- Ordinal/count-bucket MC: test distribution-first elicitation (estimate the underlying count or continuous distribution first, then integrate mass into option bins; pair with forecast-time `run_python` on the live Opus agent).
- Categorical MC: test favorite-first decomposition (elicit `P(top favorite wins)` as a binary question first, then split `1 - P(favorite)` across the field plus an explicit `Other` base rate) or unnormalized-odds elicitation before normalization.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Free diagnostic breakdown quantifies ordinal/count-MC vs categorical-MC losses and unresearched-option failure rate on archived MC questions
- [ ] #2 If Phase 1 confirms a structural elicitation failure mode, run a pre-registered Batch-API `make backtest` comparing the targeted MC elicitation arm against production on archived MC questions
<!-- AC:END -->
