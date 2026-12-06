---
id: TASK-73
title: Structural 50/25/25 weighting replay for agent-forecaster panel
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
labels:
  - aggregation
  - analysis
  - recorded-not-built
dependencies:
  - TASK-61
priority: low
type: task
ordinal: 89000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Production adopted MEAN pooling on structural grounds (`decision-42`) because the `agent_forecaster` panel is no longer exchangeable: Opus 5.5 runs the research loop and continues its conversation, while GPT-6.2 Astra and GPT-6.1 Sol read the transcript in single calls. Equal weights give 2/3 of the published forecast to two OpenAI single-call readers (including Sol 6.1, flagged in `TASK-7` as the binary outlier on 13 of 19 binaries) and 1/3 to the Anthropic agent.

Once 30-50 live `agent_forecaster` questions resolve (`TASK-61`), run a free `make aggregation_replay` check comparing equal `1/3, 1/3, 1/3` weights against structural `0.50 Opus / 0.25 Astra / 0.25 Sol` weighting (equal vendor weight Anthropic vs OpenAI, and equal weight on the researching agent vs the single-call readers). This is a structural symmetry test, not per-model peer fitting (`decision-15`); only ship if out-of-sample evidence is clean.
<!-- SECTION:DESCRIPTION:END -->
