---
id: TASK-80.5
title: Run and score the research protocol bench
status: To Do
assignee: []
created_date: '2026-12-18 23:17'
labels:
  - analysis
  - backtest
  - cost
  - research
dependencies: []
references:
  - docs/operations.md
documentation:
  - scratch_docs_and_planning/research_protocol_bench_design_2026-12-18.md
  - scratch_docs_and_planning/research_protocol_bench_plan_2026-12-18.md
parent_task_id: TASK-80
priority: medium
type: task
ordinal: 130000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The paired live comparison of the current simple research protocol and the restored Dec 11 rigor protocol now has a prospective manifest, run path and report. Haiku smokes and two Sonnet 5.5 runs have happened (medium effort, 27 questions; high effort, 25 questions, the primary read); accuracy becomes available as questions resolve, under task-103. Task 80.1 is the design receipt. This task does not authorize a run: obtain separate operator approval for the smoke and the bench, and quote live-plan before each. The rigor implementation is experiment-only. After the bench read, delete or park it and keep production on SimpleProtocol.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run the one-question smoke only after separate approval; read all saved traces before requesting bench approval. Receipts: scratch/backtest_runs/research_protocol_smoke5, smoke6, smoke7 (Haiku) and research_protocol_smoke8_sonnet_high.
- [x] #2 Run the paired bench only after separate approval; it publishes nothing and preserves process measures and costs. Receipts: scratch/backtest_runs/research_protocol_bench_sonnet (medium, 27 questions) and research_protocol_bench_sonnet_high (high, 25 questions, $9.19).
- [ ] #3 Scoring and the accuracy report are tracked in task-103.
- [ ] #4 After the report read, delete or park the experiment-only rigor implementation; production continues to use SimpleProtocol.
<!-- AC:END -->
