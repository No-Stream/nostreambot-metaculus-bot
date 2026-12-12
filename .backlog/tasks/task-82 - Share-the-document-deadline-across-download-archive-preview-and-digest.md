---
id: TASK-82
title: 'Share the document deadline across download, archive preview and digest'
status: To Do
assignee: []
created_date: '2026-12-12 18:18'
labels:
  - research
  - timing
dependencies: []
priority: medium
type: bug
ordinal: 110000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/agentic/tools.py:638–665 waits for a parse slot and a shielded archive worker without a local deadline, then grants a fresh 60 seconds for a selected member. _document_input at line 864 can run this after acquisition. The dispatch limits of 70 seconds for read_document and 90 for fetch still apply, so the practical risk is losing the local result to a generic timeout and overrunning the 65 second document allowance.

Carry one monotonic deadline through both workspace lookups and acquisition. Bound slot acquisition and worker waits by remaining time, following _local_source_digest_outcome. Give fetch its own applicable remaining allowance. Preserve the existing paid reader limits and cancellation semantics.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With controlled time, a delayed acquisition reduces time left for preview and digest. Exhaustion before acquiring a slot starts no worker. Exhaustion after preview starts no digest or paid read.
- [ ] #2 Exercise queued and running timeouts and cancellation. Return a local timeout when appropriate, release the slot exactly once when the worker finishes and prove another preview can proceed. Successful member and sheet selection still work.
<!-- AC:END -->
