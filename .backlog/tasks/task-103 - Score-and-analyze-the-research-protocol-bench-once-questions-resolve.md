---
id: TASK-103
title: Score and analyze the research protocol bench once questions resolve
status: To Do
assignee: []
created_date: '2026-12-19 21:47'
labels:
  - research-protocol-bench
  - analysis
dependencies: []
priority: high
ordinal: 132000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Sonnet 5.5 research protocol bench (rigor vs simple arm, branch bench-bitter-vs-simple-research) has two runs awaiting resolution (~2027-01-01): scratch/backtest_runs/research_protocol_bench_sonnet_high (high effort, 25 questions, $9.19) and scratch/backtest_runs/research_protocol_bench_sonnet (medium effort, 27 questions, 46432 and 46732 confirmed leaks). Trace reads: scratch/research_harness_bench_2026-12/high_qual_*.md, sonnet_qual_*.md, sonnet_root_cause.md and the full-depth reads. Caveats: many questions were near-decided by public facts on the run date (2026-12-19), so accuracy mostly rewards fetching the resolution source; 47016 is clamped identically in both arms; a few pre-research forecasts are missing; both runs predate the research brief that ships at this merge (commit 67a7fbf4 removed the forecasting template from the brief), so the comparison is paired but uses the earlier brief.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 refresh-resolutions run on both run dirs (free)
- [ ] #2 make backtest report with the hierarchical paired comparison (compare_paired): rigor minus simple overall and by type, and within-arm research value; sampler diagnostics clean
- [ ] #3 results notebook built per the notebooks skill, interpreting effort (medium vs high) and protocol, with the lookup-decided caveat
- [ ] #4 findings reported to the operator; rejected or adopted levers recorded as backlog decisions
<!-- AC:END -->
