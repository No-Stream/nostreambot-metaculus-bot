---
id: TASK-79.5
title: Remove finding validation and keep sources alongside ordinary tool results
status: To Do
assignee: []
created_date: '2026-12-12 05:31'
labels:
  - research
  - code-quality
dependencies:
  - TASK-79.4
parent_task_id: TASK-79
priority: high
type: task
ordinal: 100000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retire the typed finding bank, evidence IDs, passage quotas, quote matching, wording bans, URL provenance gates, verification tiers, deduplication, replacement rules and correction taxonomy. Remove the associated schemas, state, prompt ceremony and validation-only tests. Revisit research/agentic/{gates,provenance,artifact,loop,dispatch,tool_schemas,tool_backends}.py and evidence-only work in file, search, image and known API adapters. Preserve shared utilities and historical readers where still used.

Keep source names, URLs, available dates and actual retrieval context with results. Preserve disagreement, user-visible errors and limitations. A citation can be a source and surrounding transcript. No claim registration, evidence grading, blanket warning or replacement validation model. A program's first file cannot stand for all sources. Task 78's numbered excerpt prototype is diagnostic only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Unattributed calculations, broken links, conflicting evidence, scenario names such as Most Probable and attributed odds survive without rejection, suppression, relabeling or retry.
- [ ] #2 Useful source context, pagination and computation results survive once, including a summary printed after a long table. No code requires a caller to supply a verification tier, quote or evidence ID.
- [ ] #3 Remove obsolete writers and their dead tests. Preserve behavioral coverage for extraction, resource controls, old archive reading and public formatting.
<!-- AC:END -->
