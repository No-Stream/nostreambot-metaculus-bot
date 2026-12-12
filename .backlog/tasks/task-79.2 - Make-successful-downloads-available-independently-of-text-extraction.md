---
id: TASK-79.2
title: Make successful downloads available independently of text extraction
status: To Do
assignee: []
created_date: '2026-12-12 05:30'
labels:
  - research
dependencies:
  - TASK-79.1
parent_task_id: TASK-79
priority: high
type: task
ordinal: 97000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use a single fetch operation through the existing transports. Stream eligible downloads to the workspace. Support files beyond the ordinary 5 MiB in-memory ceiling within measured bounds. Separate storage from the cheap text or image preview. Fetch returns a useful path and actual status even for unfamiliar formats or failed extraction. Retain targeted reads, archive inventory, sheet selection, offsets and remote document answers. A remote answer may have no local bytes.

Start with research/fetch_ladder/classify.py:707, research/source_documents.py:299, research/fetch_ladder/run_cache.py and research/agentic/tools.py. Cover provider, direct fetch, document and data connector paths. Reuse existing limits on decompression and processing. Avoid eagerly converting unrelated members, storing a partial parse as complete or introducing another download tool.

Task 77 and scratch/residual_2026-12-11/dissent/harness/archives/swiss_archive_replay.csv document the failure. The November 4 target used 37,444 characters but an unrelated station table exhausted the shared two-million-character budget.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The original ZIP is available to Python after ordinary fetch, a named-member fetch and a targeted document read. A preview failure leaves completed bytes usable and identifies the real failure.
- [ ] #2 A large workbook, unknown binary and text larger than context remain inspectable. Reopening local data does not fetch again or silently trigger a paid escalation.
- [ ] #3 Interrupted and over-budget transfers are distinguishable from complete downloads. Existing inputs survive. Access and resource limits still apply.
- [ ] #4 Use portable offline fixtures in CI and separately replay the three available Swiss captures. Record the results without committing private sources.
<!-- AC:END -->
