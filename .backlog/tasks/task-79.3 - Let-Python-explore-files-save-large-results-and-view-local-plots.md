---
id: TASK-79.3
title: 'Let Python explore files, save large results and view local plots'
status: Done
assignee: []
created_date: '2026-12-12 05:30'
updated_date: '2026-12-12 06:11'
labels:
  - research
dependencies:
  - TASK-79.2
parent_task_id: TASK-79
priority: high
type: task
ordinal: 98000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Offer run_python(code) in the question directory. Drop the need to declare evidence inputs. A fresh process per invocation can use normal file operations and installed libraries. Allow multi-file joins, streaming analysis, saved scripts, intermediate tables, sensitivity analysis and local plots. Support viewing a generated image through the existing viewer. Show actionable errors and remaining usable paths. Serialize conflicting writes while keeping independent reads parallel.

Use one presentation of code and output. For large output save the full result within available space, return a short beginning and end with the omitted extent and path, and let the researcher reopen the middle without rerunning the program. Keep every returned preview and subsequent read in the research transcript. No private research Python mode or persistent interpreter. Preserve bounded Python in the later forecast continuation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A calculation with no source file, a join of two inputs and a script that reuses a saved intermediate result all work. Origins remain available without claiming proof of which files were read.
- [x] #2 Long code, an oversized line and a table whose total comes last retain usable results. Output exhaustion never masquerades as a complete file. A failed calculation can be corrected on a later call.
- [x] #3 The November 29 example distinguishes three of 38 qualifying observations on November 16 from all missing on November 23 and two qualifying regional forecast medians that week. Neither a missing week nor a count of regional medians becomes a national forecast by default.
- [x] #4 The researcher can generate and inspect a local plot. The session records each call, error, visible result and viewed image so task 79.6 can deliver them intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Local replay of the November 29 case found three qualifying observations among 38 on November 16. November 23 had zero observations and two qualifying regional forecast medians. This does not determine a national count forecast. The portable Python tests cover output reuse, error correction, isolation, plots and space exhaustion.
<!-- SECTION:NOTES:END -->
