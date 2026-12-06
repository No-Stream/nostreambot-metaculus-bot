---
id: TASK-58
title: Add Astra as a second agent
status: To Do
assignee: []
created_date: '2026-12-04 09:49'
labels:
  - recorded-not-built
  - roster
dependencies: []
priority: low
type: spike
ordinal: 74000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add GPT-6.2 Astra as a second agent after evaluating the one-loop Opus design. Keep this separate from WI-10; it is a later experiment.

Context and receipt: the agent-forecaster plan section 4 names Astra as a second agent if this change works; section 2 records the 2026-12-03 leaderboard pair (agent 19.6, single prompt -0.9 on the same 85 Fall 2026 questions, both with wide intervals). Do not treat that pair as our own production effect.

Revisit after the one-loop era has enough resolved questions for an informative comparison.

2026-12-05 brainstorm notes:
- Long-term bitter-pilled North Star: 3x fully independent end-to-end frontier agents blended (three independent superforecasters).
- Diagnostic gate from `TASK-61`: compare Opus's own score vs Astra and Sol reading Opus's transcript on the first ~30 live questions; if Opus clearly outperforms the transcript readers, running independent trajectories is carrying real information edge.
- Cheaper stepping stone before an Astra agent: `gpt-6.1-sol` as the second independent agent ($2/$10 vs Astra's $8/$40; Fall 2026 leaderboard Sol agent 16.0 vs -2.8 single prompt; fall trace index +3.9 own-minus-published), paired with Opus agent + single-call Astra reader.
- Optional budget-allocation variant if adding Astra under the ~$3/question ceiling: lean verification loop on deep exact-match prediction-market questions and a second independent agent on no-market questions (avoid fragile disagreement-triggered routing like the retired conditional stacker).
<!-- SECTION:DESCRIPTION:END -->
