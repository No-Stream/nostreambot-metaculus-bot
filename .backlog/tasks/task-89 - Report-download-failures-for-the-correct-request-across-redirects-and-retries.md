---
id: TASK-89
title: Report download failures for the correct request across redirects and retries
status: Done
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 19:40'
labels:
  - research
dependencies: []
priority: medium
type: bug
ordinal: 117000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/workspace.py:68 stores the failure at the final URL. fetch_ladder/ladder.py:288 aliases only successful paths. agentic/tools.py:984–993 replaces any error for the original URL with a previously recorded failure. An oversized redirect can lose the reason, while an interrupted revision can hide a later selector error and still expose an older file.

Associate the failure with the current read and carry it back through the ladder and adapter. Prefer a request result over copying sticky dictionary entries across aliases. Keep earlier complete revisions usable without suggesting they came from the failed attempt.

Mocked redirect and retry checks reproduced both failures. An error stored at the landing URL was invisible at the requested URL, and an earlier workspace failure replaced a later 404. tests/test_workspace_download.py already covers an over-budget download with previously saved input. Extend that coverage through the public handlers and a partially reserved stream.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Redirect to a response that crosses the per-file cap and separately the remaining workspace quota after at least one chunk. The public tool reports the actual limit, no partial bytes remain and prior inputs and reservations are intact.
- [x] #2 After a successful download and interrupted revision, request an invalid member or sheet. Preserve its own selection error and the earlier bytes. Check subsequent success and independent same-URL requests do not inherit errors.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Download failures travel with the request result through the adapter. tests/test_workspace_download.py checks both byte limits through redirects after partial writes, interrupted revisions, selector errors and successful retries.
<!-- SECTION:FINAL_SUMMARY:END -->
