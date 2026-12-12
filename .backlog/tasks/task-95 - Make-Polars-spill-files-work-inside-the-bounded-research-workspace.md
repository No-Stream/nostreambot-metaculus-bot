---
id: TASK-95
title: Make Polars spill files work inside the bounded research workspace
status: To Do
assignee: []
created_date: '2026-12-12 18:22'
labels:
  - research
  - ops
dependencies: []
priority: medium
type: bug
ordinal: 123000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. A local real-sandbox check found a different failure from the suspected virtual memory ceiling. Using metaculus_bot/research/agentic/python_tool.py:37 with a CSV header year,units,code and 3,145,728 newline-terminated rows of 2026,12345,ABCD (48 MiB plus header), pl.read_csv returned the right shape and units sum 38,834,012,160. Worker panics from trying to create /var/tmp/polars-unknown/spill filled and truncated tool output despite status ok. A 200-row control ran cleanly. PyArrow read the large input successfully in a separate process.

Setting POLARS_OOC_SPILL_DIR to the workspace before import changed the failing path to work/<pid> with operation not permitted. POLARS_TEMP_DIR and POLARS_TEMP_DIR_BASE_PATH alone left the original error. Identify the denied operation in the real runner and use supported, workspace-confined temporary storage. Keep the filesystem, process, network and resource restrictions in python_runner.py:15 intact. Do not suppress stderr, raise limits or conclude that address space ran out from this observation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Reproduce with the real sandbox. Read and aggregate a deterministic CSV large enough to exercise spilling. Verify a clean, usable result by parsing the complete program output and comparing dimensions and totals with the generated data. Exercise PyArrow separately.
- [ ] #2 Verify temporary writes count toward the work allowance and are cleaned up on success and cancellation. Recheck read-only inputs, denied outside access and recovery on quota exhaustion. Observe virtual memory separately from resident usage before proposing any memory change.
<!-- AC:END -->
